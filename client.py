"""
client.py
基于 TCP 通信的联邦学习系统 —— 客户端核心代码
"""

import argparse
import os
import pickle
import socket
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset

from model import build_model
from tcp_utils import recv_msg, send_msg

# 网络配置
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 9999

# 训练配置
LOCAL_EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 0.01

BASE_DIR = Path(__file__).resolve().parent


class FederatedClient:
    def __init__(
        self,
        client_id: int,
        server_host: str = SERVER_HOST,
        server_port: int = SERVER_PORT,
        delay_round: int = -1,
        delay_seconds: float = 0.0,
    ):
        self.client_id = client_id
        self.server_host = server_host
        self.server_port = server_port
        self.delay_round = delay_round
        self.delay_seconds = delay_seconds
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 客户端只能加载自己的本地数据文件，不能读取其他客户端或全局数据。
        self.train_loader, self.data_size = self._load_data()

        self.model = build_model().to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.socket = None

        print(
            f"[Client_{client_id}] 初始化完成，设备: {self.device}, "
            f"本地样本数: {self.data_size}"
        )

    def _load_data(self):
        """加载客户端本地分割数据，支持常见 .pt 数据格式。"""
        data_path = BASE_DIR / f"client{self.client_id}_data.pt"

        try:
            data = torch.load(data_path, map_location="cpu")
            dataset = self._build_dataset(data)
            data_size = len(dataset)

            if data_size == 0:
                raise ValueError("本地数据集为空，无法参与训练")

            train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
            print(
                f"[Client_{self.client_id}] 成功加载数据: {data_path.name}, "
                f"样本数: {data_size}"
            )
            return train_loader, data_size

        except FileNotFoundError:
            print(f"[Client_{self.client_id}] 错误: 找不到数据文件 {data_path}")
            raise
        except Exception as e:
            print(f"[Client_{self.client_id}] 数据加载失败: {e}")
            raise

    def _build_dataset(self, data):
        if isinstance(data, dict):
            key_pairs = (
                ("images", "labels"),
                ("data", "target"),
                ("x", "y"),
            )
            for x_key, y_key in key_pairs:
                if x_key in data and y_key in data:
                    return self._build_tensor_dataset(data[x_key], data[y_key])
            raise ValueError(f"字典数据格式不支持，当前键: {list(data.keys())}")

        if isinstance(data, (tuple, list)) and len(data) == 2:
            return self._build_tensor_dataset(data[0], data[1])

        if isinstance(data, Dataset):
            return data

        raise ValueError(f"数据格式不支持，当前类型: {type(data)}")

    @staticmethod
    def _build_tensor_dataset(images, labels):
        if not torch.is_tensor(images) or not torch.is_tensor(labels):
            raise TypeError("图像和标签必须是 torch.Tensor")

        images = images.detach().clone()
        labels = labels.detach().clone().long()

        if images.ndim == 2 and images.shape[1] == 28 * 28:
            images = images.view(-1, 1, 28, 28)
        elif images.ndim == 3:
            images = images.unsqueeze(1)

        if images.ndim != 4:
            raise ValueError(f"图像张量形状不支持: {tuple(images.shape)}")

        if images.dtype == torch.uint8:
            images = images.float() / 255.0
        else:
            images = images.float()

        if len(images) != len(labels):
            raise ValueError(f"图像和标签数量不一致: {len(images)} vs {len(labels)}")

        return TensorDataset(images, labels)

    def connect_to_server(self):
        """建立与服务端的 TCP 连接。"""
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.socket.connect((self.server_host, self.server_port))
            print(
                f"[Client_{self.client_id}] 成功连接到服务端 "
                f"{self.server_host}:{self.server_port}"
            )
            return True
        except Exception as e:
            print(f"[Client_{self.client_id}] 连接服务端失败: {e}")
            self.socket.close()
            self.socket = None
            return False

    def receive_global_model(self):
        """接收服务端下发的全局模型。"""
        try:
            model_bytes = recv_msg(self.socket)
            global_weights = pickle.loads(model_bytes)
            print(
                f"[Client_{self.client_id}] 接收全局模型成功，"
                f"大小: {len(model_bytes) / 1024:.2f} KB"
            )
            return global_weights
        except Exception as e:
            print(f"[Client_{self.client_id}] 接收全局模型失败: {e}")
            raise

    def local_train(self, global_weights):
        """在本地数据上训练模型，并返回 CPU 上的 state_dict。"""
        self.model.load_state_dict(global_weights)
        self.model.train()

        optimizer = optim.SGD(self.model.parameters(), lr=LEARNING_RATE, momentum=0.9)
        total_loss = 0.0
        total_batches = 0

        start_time = time.perf_counter()
        print(f"[Client_{self.client_id}] 开始本地训练 (Epochs: {LOCAL_EPOCHS})")

        for epoch in range(LOCAL_EPOCHS):
            epoch_loss = 0.0
            batch_count = 0

            for data, target in self.train_loader:
                data = data.to(self.device)
                target = target.to(self.device)

                optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                batch_count += 1

            if batch_count == 0:
                raise RuntimeError("本轮没有可训练 batch，请检查数据集")

            avg_epoch_loss = epoch_loss / batch_count
            total_loss += epoch_loss
            total_batches += batch_count
            print(
                f"[Client_{self.client_id}] Epoch {epoch + 1}/{LOCAL_EPOCHS} "
                f"完成，Loss: {avg_epoch_loss:.4f}"
            )

        train_time = time.perf_counter() - start_time
        avg_loss = total_loss / total_batches
        print(
            f"[Client_{self.client_id}] 本地训练完成，平均 Loss: {avg_loss:.4f}，"
            f"耗时: {train_time:.2f}s"
        )

        trained_weights = {
            key: value.detach().cpu()
            for key, value in self.model.state_dict().items()
        }
        return trained_weights, avg_loss, train_time

    def send_model_update(self, round_num, trained_weights, train_loss, train_time):
        """发送模型更新到服务端。"""
        payload = {
            "client_id": self.client_id,
            "round": round_num,
            "weights": trained_weights,
            "data_size": self.data_size,
            "train_loss": train_loss,
            "train_time": train_time,
        }
        payload_bytes = pickle.dumps(payload)

        try:
            send_msg(self.socket, payload_bytes)
            print(
                f"[Client_{self.client_id}] 发送模型更新成功，"
                f"大小: {len(payload_bytes) / 1024:.2f} KB"
            )
            return True
        except Exception as e:
            print(f"[Client_{self.client_id}] 发送模型更新失败: {e}")
            return False

    def maybe_delay(self, round_num):
        """按配置模拟弱网/掉队客户端。delay_round=0 表示每轮都延迟。"""
        if self.delay_seconds <= 0:
            return
        if self.delay_round not in (0, round_num):
            return

        print(
            f"[Client_{self.client_id}] 模拟弱网延迟: "
            f"第 {round_num} 轮发送前 sleep({self.delay_seconds}s)"
        )
        time.sleep(self.delay_seconds)

    def run(self, total_rounds: int = 5):
        """运行客户端主循环。"""
        if not self.connect_to_server():
            print(f"[Client_{self.client_id}] 无法连接到服务端，退出")
            return

        print(f"[Client_{self.client_id}] 开始参与联邦学习，共 {total_rounds} 轮")

        try:
            for round_num in range(1, total_rounds + 1):
                print(f"\n{'=' * 40}")
                print(f"[Client_{self.client_id}] ===== 第 {round_num}/{total_rounds} 轮 =====")
                print(f"{'=' * 40}")

                global_weights = self.receive_global_model()
                trained_weights, train_loss, train_time = self.local_train(global_weights)
                self.maybe_delay(round_num)

                if not self.send_model_update(round_num, trained_weights, train_loss, train_time):
                    break

        except Exception as e:
            print(f"[Client_{self.client_id}] 运行出错: {e}")
        finally:
            if self.socket:
                self.socket.close()
            print(f"\n[Client_{self.client_id}] 联邦学习结束，连接已关闭")


def parse_args():
    parser = argparse.ArgumentParser(description="联邦学习客户端")
    parser.add_argument("client_id", nargs="?", type=int, default=None, help="客户端ID: 1,2,3")
    parser.add_argument("--host", default=os.environ.get("SERVER_HOST", SERVER_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SERVER_PORT", SERVER_PORT)))
    parser.add_argument("--rounds", type=int, default=int(os.environ.get("TOTAL_ROUNDS", 5)))
    parser.add_argument(
        "--delay-round",
        type=int,
        default=int(os.environ.get("CLIENT_DELAY_ROUND", -1)),
        help="模拟弱网的轮次；0 表示每轮；默认不延迟",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=float(os.environ.get("CLIENT_DELAY_SECONDS", 0)),
        help="发送模型更新前延迟的秒数",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    client_id = args.client_id

    if client_id is None:
        print("使用方法: python client.py <client_id>  # client_id=1,2,3")
        client_id = 1

    if client_id < 1 or client_id > 3:
        print(f"错误: 客户端ID必须在 1-3 之间，当前值: {client_id}")
        raise SystemExit(1)

    client = FederatedClient(
        client_id=client_id,
        server_host=args.host,
        server_port=args.port,
        delay_round=args.delay_round,
        delay_seconds=args.delay_seconds,
    )
    client.run(total_rounds=args.rounds)
