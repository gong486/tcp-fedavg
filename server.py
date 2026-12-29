"""
server.py
基于 TCP 通信的联邦学习系统 —— 服务端核心代码

功能实现：
1. 多线程并发接收：为主线程及 3 个客户端线程构建同步机制。
2. 解决 TCP 粘包：调用 tcp_utils.py 处理 8 字节长度头+负载的接收。
3. 联邦平均聚合（FedAvg）：根据客户端本地样本数量进行权重的加权平均。
4. 网络状态监测：嵌入 NetworkMonitor 实现广播、接收耗时及准确率的日志输出。
"""

import socket
import threading
import io
import pickle
import copy
import os
import time
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import build_model
from tcp_utils import send_msg, recv_msg
from monitor import NetworkMonitor

# 全局网络及训练参数配置
SERVER_HOST = '127.0.0.1'
SERVER_PORT = 9999
NUM_CLIENTS = 3
TOTAL_ROUNDS = int(os.environ.get('TOTAL_ROUNDS', 5))
CLIENT_TIMEOUT = int(os.environ.get('CLIENT_TIMEOUT', 100))  # 客户端超时时间（秒）


class FederatedServer:
    def __init__(self):
        # 1. 实例化本地全局模型
        self.global_model = build_model()
        self.global_weights = self.global_model.state_dict()

        # 2. 初始化Socket
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((SERVER_HOST, SERVER_PORT))
        self.server_socket.listen(5)

        # 3. 客户端管理
        self.client_sockets = {}
        self.client_addresses = {}
        self.client_weights = {}
        self.client_sizes = {}

        # 4. 同步控制
        self.lock = threading.Lock()
        self.round_ready = threading.Event()  # 用于等待本轮结束
        self.current_round = 0
        self.received_clients = set()  # 记录本轮已收到的客户端

        # 5. 网络监控
        self.monitor = NetworkMonitor()

        # 6. 加载真实测试集
        self.test_loader = self._load_test_dataset()

        # 7. 记录训练历史
        self.accuracy_history = []

    def _load_test_dataset(self):
        """
        加载测试集数据
        优先从 test_data.pt 加载，否则使用模拟数据
        """
        try:
            # 尝试加载真实测试集
            test_data = torch.load("test_data.pt")

            if isinstance(test_data, dict):
                # 支持 {'images': tensor, 'labels': tensor} 格式
                if 'images' in test_data and 'labels' in test_data:
                    dataset = TensorDataset(test_data['images'], test_data['labels'])
                elif 'data' in test_data and 'target' in test_data:
                    dataset = TensorDataset(test_data['data'], test_data['target'])
                else:
                    raise ValueError(f"测试集格式不支持，键: {test_data.keys()}")
            elif isinstance(test_data, tuple):
                x, y = test_data
                dataset = TensorDataset(x, y)
            else:
                dataset = test_data

            test_loader = DataLoader(dataset, batch_size=64, shuffle=False)
            print(f"[系统] 成功加载真实测试集，样本数: {len(dataset)}")
            return test_loader

        except FileNotFoundError:
            print("[系统] 警告: 未找到 test_data.pt，使用模拟测试数据")
            return self._create_mock_test_data()
        except Exception as e:
            print(f"[系统] 测试集加载失败: {e}，使用模拟数据")
            return self._create_mock_test_data()

    def _create_mock_test_data(self):
        """创建模拟测试数据（当真实测试集不存在时使用）"""
        mock_x = torch.randn(500, 1, 28, 28)
        mock_y = torch.randint(0, 10, (500,))
        dataset = TensorDataset(mock_x, mock_y)
        return DataLoader(dataset, batch_size=64, shuffle=False)

    def evaluate_global_model(self):
        """评估当前全局模型在测试集上的分类准确率"""
        self.global_model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                outputs = self.global_model(data)
                _, predicted = torch.max(outputs.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        accuracy = correct / total if total > 0 else 0.0
        return accuracy

    def broadcast_global_model(self, round_num):
        """广播全局模型到所有客户端"""
        buffer = io.BytesIO()
        pickle.dump(self.global_weights, buffer)
        model_bytes = buffer.getvalue()

        size_kb = NetworkMonitor.get_payload_size_kb(model_bytes)

        self.monitor.start_timer("broadcast")

        disconnected_clients = []
        for client_id, sock in self.client_sockets.items():
            try:
                send_msg(sock, model_bytes)
            except Exception as e:
                print(f"[错误] 向 Client_{client_id} 发送广播失败: {e}")
                disconnected_clients.append(client_id)

        # 移除断开连接的客户端
        for client_id in disconnected_clients:
            self._remove_client(client_id)

        latency = self.monitor.stop_timer("broadcast")
        NetworkMonitor.log_broadcast(round_num, size_kb, latency)

        return len(disconnected_clients) == 0  # 返回是否全部发送成功

    def _remove_client(self, client_id):
        """移除断开的客户端"""
        with self.lock:
            if client_id in self.client_sockets:
                try:
                    self.client_sockets[client_id].close()
                except:
                    pass
                del self.client_sockets[client_id]
            self.client_addresses.pop(client_id, None)
            self.client_weights.pop(client_id, None)
            self.client_sizes.pop(client_id, None)
            self.received_clients.discard(client_id)
        print(f"[系统] 客户端 Client_{client_id} 已被移除")

    def handle_client(self, client_socket, client_id, address):
        """处理单个客户端的通信（带超时机制）"""
        print(f"[系统] 客户端 Client_{client_id} 通信线程已建立，地址: {address}")

        # 设置 socket 超时
        client_socket.settimeout(CLIENT_TIMEOUT)

        for round_num in range(1, TOTAL_ROUNDS + 1):
            try:
                # 开始接收计时
                self.monitor.start_timer(f"recv_{client_id}")

                # 接收客户端更新（带超时）
                try:
                    received_bytes = recv_msg(client_socket)
                except socket.timeout:
                    print(f"[警告] Client_{client_id} 在第 {round_num} 轮超时（>{CLIENT_TIMEOUT}s），跳过该节点")
                    # 标记该客户端本轮未提交
                    with self.lock:
                        if client_id in self.client_sockets:
                            # 不将该客户端加入本轮已接收集合
                            pass
                    continue

                latency = self.monitor.stop_timer(f"recv_{client_id}")
                size_kb = NetworkMonitor.get_payload_size_kb(received_bytes)
                NetworkMonitor.log_receive(round_num, client_id, size_kb, latency)

                # 反序列化
                client_payload = pickle.loads(received_bytes)

                payload_round = client_payload.get('round')
                if payload_round is not None and payload_round != round_num:
                    print(
                        f"[警告] Client_{client_id} 迟到/错轮更新: "
                        f"payload_round={payload_round}, 当前接收轮次={round_num}，已丢弃"
                    )
                    continue

                payload_client_id = client_payload.get('client_id')
                if payload_client_id is not None and payload_client_id != client_id:
                    print(
                        f"[警告] Client_{client_id} 上报的 client_id={payload_client_id} "
                        f"与连接编号不一致，继续按连接编号处理"
                    )

                train_loss = client_payload.get('train_loss')
                train_time = client_payload.get('train_time')
                if train_loss is not None and train_time is not None:
                    print(
                        f"[Round {round_num}] [训练] Client_{client_id} "
                        f"Loss: {train_loss:.4f} | 本地训练耗时: {train_time:.2f}s"
                    )

                # 存入缓存
                with self.lock:
                    self.client_weights[client_id] = client_payload['weights']
                    self.client_sizes[client_id] = client_payload['data_size']
                    self.received_clients.add(client_id)

                # 等待本轮结束信号（由主线程控制）
                # 注意：这里不能阻塞等待，否则无法接收其他信号
                # 改为等待一个短暂时间后检查本轮是否结束
                wait_start = time.time()
                while self.current_round == round_num:
                    if time.time() - wait_start > 30:  # 最长等待30秒
                        break
                    time.sleep(0.1)

            except (ConnectionError, BrokenPipeError, pickle.UnpicklingError) as e:
                print(f"[警告] Client_{client_id} 在第 {round_num} 轮异常: {e}")
                self._remove_client(client_id)
                break
            except Exception as e:
                print(f"[错误] Client_{client_id} 未知错误: {e}")
                self._remove_client(client_id)
                break

    def federated_aggregate(self):
        """
        FedAvg 聚合算法
        根据每个客户端本地样本数量进行加权平均
        只使用已收到更新的客户端
        """
        with self.lock:
            # 获取本轮实际收到更新的客户端
            active_clients = list(self.client_weights.keys())
            if not active_clients:
                print("[聚合] 警告：没有收到任何客户端更新，跳过本轮聚合")
                return False

            # 只计算活跃客户端的样本总数
            total_samples = sum(self.client_sizes[cid] for cid in active_clients)

        if total_samples == 0:
            print("[聚合] 错误：无有效样本，放弃聚合")
            return False

        print(f"[聚合] 开始 FedAvg，有效客户端数: {len(active_clients)}/{NUM_CLIENTS}")
        print(f"[聚合] 总样本数: {total_samples}")

        with self.lock:
            print(f"[聚合] 客户端样本分布: { {cid: self.client_sizes[cid] for cid in active_clients} }")

        # 初始化聚合权重
        aggregated_weights = copy.deepcopy(self.global_weights)
        for key in aggregated_weights.keys():
            aggregated_weights[key] = torch.zeros_like(aggregated_weights[key], dtype=torch.float32)

        # 加权求和
        with self.lock:
            for client_id in active_clients:
                weight_factor = self.client_sizes[client_id] / total_samples
                print(f"[聚合] Client_{client_id} 权重系数: {weight_factor:.4f}")

                for key in aggregated_weights.keys():
                    client_layer = self.client_weights[client_id][key].float()
                    aggregated_weights[key] += client_layer * weight_factor

        # 更新全局模型
        self.global_weights = aggregated_weights
        self.global_model.load_state_dict(self.global_weights)
        print("[聚合] FedAvg 完成，全局模型已更新")
        return True

    def _reset_round_state(self):
        """重置轮次状态（清空缓存）"""
        with self.lock:
            self.client_weights.clear()
            self.client_sizes.clear()
            self.received_clients.clear()

    def run(self):
        """服务端主循环"""
        print("=" * 70)
        print("基于 TCP 通信的分布式联邦学习服务端系统（修复版）")
        print(f"监听端口: {SERVER_PORT} | 需要客户端数: {NUM_CLIENTS}")
        print(f"客户端超时: {CLIENT_TIMEOUT} 秒")
        print("=" * 70)

        # 等待客户端连接
        client_count = 0
        while client_count < NUM_CLIENTS:
            try:
                # 设置服务器 socket 接受连接的超时
                self.server_socket.settimeout(30)
                sock, addr = self.server_socket.accept()
                client_count += 1
                client_id = client_count

                self.client_sockets[client_id] = sock
                self.client_addresses[client_id] = addr

                print(f"[系统] Client_{client_id} 已连接 (当前: {client_count}/{NUM_CLIENTS})")
            except socket.timeout:
                if client_count > 0:
                    print(f"[系统] 等待更多客户端连接... (当前: {client_count}/{NUM_CLIENTS})")
                continue

        print(f"\n[系统] {NUM_CLIENTS} 个客户端已全部就绪，开始联邦学习\n")

        # 收齐客户端后再启动接收线程，避免线程在广播前就因短超时而推进轮次。
        for client_id, sock in self.client_sockets.items():
            client_thread = threading.Thread(
                target=self.handle_client,
                args=(sock, client_id, self.client_addresses[client_id]),
                daemon=True
            )
            client_thread.start()

        # 联邦学习轮次
        for round_num in range(1, TOTAL_ROUNDS + 1):
            print(f"\n{'='*70}")
            print(f">>>>>>> 第 {round_num}/{TOTAL_ROUNDS} 轮 <<<<<<<")
            print(f"{'='*70}")

            # 重置轮次状态
            self._reset_round_state()
            self.current_round = round_num

            # 检查活跃客户端数量
            with self.lock:
                active_client_count = len(self.client_sockets)
            if active_client_count == 0:
                print("[错误] 没有活跃客户端，系统终止")
                break

            # 广播全局模型
            broadcast_success = self.broadcast_global_model(round_num)
            if not broadcast_success:
                print("[警告] 部分客户端广播失败，继续使用剩余客户端")

            # 等待客户端上传更新（带超时）
            print(f"[系统] 等待客户端上传模型更新（超时: {CLIENT_TIMEOUT}秒）...")
            wait_start = time.time()

            # 循环等待，直到收到足够多的客户端更新或超时
            while True:
                with self.lock:
                    received_count = len(self.received_clients)
                if received_count >= len(self.client_sockets):
                    # 收到了所有活跃客户端的更新
                    print(f"[系统] 已收到所有 {received_count} 个活跃客户端的更新")
                    break

                if time.time() - wait_start > CLIENT_TIMEOUT + 5:
                    # 超时：使用已收到的客户端进行聚合
                    with self.lock:
                        received_count = len(self.received_clients)
                    print(f"[系统] 等待超时，使用已收到的 {received_count} 个客户端进行聚合")
                    break

                time.sleep(0.5)

            # 执行聚合
            success = self.federated_aggregate()

            if success:
                # 评估准确率
                accuracy = self.evaluate_global_model()
                self.accuracy_history.append(accuracy)
                NetworkMonitor.log_accuracy(round_num, accuracy)
            else:
                print(f"[错误] 第 {round_num} 轮聚合失败，跳过")
                # 即使聚合失败，也添加一个占位符保持列表长度一致
                if self.accuracy_history:
                    self.accuracy_history.append(self.accuracy_history[-1])
                else:
                    self.accuracy_history.append(0.0)

            print(f"\n>>>>>>> 第 {round_num} 轮完成 <<<<<<<\n")

        # 输出最终结果
        print("\n" + "=" * 70)
        print("联邦学习完成！最终结果：")
        for i, acc in enumerate(self.accuracy_history, 1):
            if i <= TOTAL_ROUNDS:
                print(f"  Round {i}: {acc*100:.2f}%")
        if self.accuracy_history:
            print(f"  最终准确率: {self.accuracy_history[-1]*100:.2f}%")

        # 保存训练日志
        self._save_training_log()

        # 关闭连接
        print("\n[系统] 释放网络资源...")
        for sock in self.client_sockets.values():
            try:
                sock.close()
            except:
                pass
        self.server_socket.close()
        print("[系统] 服务端已关闭")
        print("=" * 70)

    def _save_training_log(self):
        """保存训练日志到文件"""
        import json
        log_data = {
            'rounds': list(range(1, len(self.accuracy_history) + 1)),
            'accuracy': [acc * 100 for acc in self.accuracy_history]
        }
        with open('latest_run.json', 'w') as f:
            json.dump(log_data, f, indent=2)
        print("[系统] 训练结果已保存到 latest_run.json")


if __name__ == "__main__":
    server = FederatedServer()
    server.run()
