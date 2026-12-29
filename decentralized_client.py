"""
decentralized_client.py
去中心化环状联邦学习客户端。

拓扑: Client_1 -> Client_2 -> Client_3 -> Client_1
每个节点既监听 TCP 端口，也主动连接下一个节点发送模型。
"""

import argparse
import pickle
import socket
import threading
import time

import torch

from client import FederatedClient
from model import build_model
from tcp_utils import recv_msg, send_msg

NUM_CLIENTS = 3
DEFAULT_HOST = "127.0.0.1"
DEFAULT_BASE_PORT = 10000
DEFAULT_ROUNDS = 5


class DecentralizedRingClient:
    def __init__(
        self,
        client_id: int,
        host: str = DEFAULT_HOST,
        base_port: int = DEFAULT_BASE_PORT,
        rounds: int = DEFAULT_ROUNDS,
        bootstrap: bool = False,
        delay_round: int = -1,
        delay_seconds: float = 0.0,
    ):
        self.client_id = client_id
        self.host = host
        self.base_port = base_port
        self.rounds = rounds
        self.bootstrap = bootstrap
        self.stop_event = threading.Event()

        self.listen_port = self._port_for(client_id)
        self.next_id = client_id % NUM_CLIENTS + 1
        self.next_port = self._port_for(self.next_id)

        self.trainer = FederatedClient(
            client_id=client_id,
            delay_round=delay_round,
            delay_seconds=delay_seconds,
        )

        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.listen_port))
        self.server_socket.listen(5)
        self.server_socket.settimeout(1.0)

        print(
            f"[Client_{self.client_id}] 去中心化节点启动: "
            f"listen={self.host}:{self.listen_port}, "
            f"next=Client_{self.next_id}({self.host}:{self.next_port}), "
            f"bootstrap={self.bootstrap}"
        )

    def _port_for(self, client_id: int) -> int:
        return self.base_port + client_id

    def start(self):
        listener = threading.Thread(target=self._serve, daemon=True)
        listener.start()

        # 给其他节点一点启动监听的时间。
        time.sleep(2)

        if self.bootstrap:
            self._start_first_round()

        try:
            while not self.stop_event.is_set():
                time.sleep(0.5)
        finally:
            self.server_socket.close()
            print(f"[Client_{self.client_id}] 去中心化节点已退出")

    def _serve(self):
        while not self.stop_event.is_set():
            try:
                sock, address = self.server_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            with sock:
                try:
                    payload = pickle.loads(recv_msg(sock))
                    self._handle_payload(payload, address)
                except Exception as e:
                    print(f"[Client_{self.client_id}] 接收/处理消息失败: {e}")

    def _start_first_round(self):
        model = build_model()
        weights, loss, train_time = self.trainer.local_train(model.state_dict())
        self.trainer.maybe_delay(1)

        payload = {
            "type": "weights",
            "round": 1,
            "step": 1,
            "sender_id": self.client_id,
            "weights": weights,
            "samples_seen": self.trainer.data_size,
            "path": [self.client_id],
            "metrics": {
                self.client_id: {
                    "loss": loss,
                    "train_time": train_time,
                    "data_size": self.trainer.data_size,
                }
            },
        }
        print("[Client_1] 第 1 轮启动，完成本地训练后发送给 Client_2")
        self._send_to_next(payload)

    def _handle_payload(self, payload, address):
        msg_type = payload.get("type")
        if msg_type == "stop":
            print(f"[Client_{self.client_id}] 收到停止消息，来源: {address}")
            ttl = payload.get("ttl", 0)
            if ttl > 1:
                payload["ttl"] = ttl - 1
                self._send_to_next(payload)
            self.stop_event.set()
            return

        if msg_type != "weights":
            print(f"[Client_{self.client_id}] 未知消息类型: {msg_type}")
            return

        round_num = payload["round"]
        step = payload["step"]
        weights = payload["weights"]
        print(
            f"[Client_{self.client_id}] 收到 Client_{payload.get('sender_id')} "
            f"的模型 | Round {round_num} | Step {step}/{NUM_CLIENTS} | "
            f"Path: {payload.get('path')}"
        )

        if self.bootstrap and step >= NUM_CLIENTS:
            self._finish_round(payload)
            return

        trained_weights, loss, train_time = self.trainer.local_train(weights)
        self.trainer.maybe_delay(round_num)

        payload["sender_id"] = self.client_id
        payload["weights"] = trained_weights
        payload["step"] = step + 1
        payload["samples_seen"] = payload.get("samples_seen", 0) + self.trainer.data_size
        payload.setdefault("path", []).append(self.client_id)
        payload.setdefault("metrics", {})[self.client_id] = {
            "loss": loss,
            "train_time": train_time,
            "data_size": self.trainer.data_size,
        }

        print(
            f"[Client_{self.client_id}] Round {round_num} 本地训练完成，"
            f"发送给 Client_{self.next_id}"
        )
        self._send_to_next(payload)

    def _finish_round(self, payload):
        round_num = payload["round"]
        print("=" * 70)
        print(
            f"[Client_{self.client_id}] Round {round_num} 环状训练完成 | "
            f"路径: {payload.get('path')} | 累计样本数: {payload.get('samples_seen')}"
        )
        for cid, metrics in sorted(payload.get("metrics", {}).items()):
            print(
                f"  Client_{cid}: Loss={metrics['loss']:.4f}, "
                f"TrainTime={metrics['train_time']:.2f}s, "
                f"DataSize={metrics['data_size']}"
            )
        print("=" * 70)

        if round_num >= self.rounds:
            torch.save(payload["weights"], "decentralized_final_model.pt")
            print("[Client_1] 去中心化训练完成，最终模型已保存到 decentralized_final_model.pt")
            self._send_to_next({"type": "stop", "origin_id": self.client_id, "ttl": NUM_CLIENTS - 1})
            self.stop_event.set()
            return

        next_round = round_num + 1
        trained_weights, loss, train_time = self.trainer.local_train(payload["weights"])
        self.trainer.maybe_delay(next_round)
        next_payload = {
            "type": "weights",
            "round": next_round,
            "step": 1,
            "sender_id": self.client_id,
            "weights": trained_weights,
            "samples_seen": self.trainer.data_size,
            "path": [self.client_id],
            "metrics": {
                self.client_id: {
                    "loss": loss,
                    "train_time": train_time,
                    "data_size": self.trainer.data_size,
                }
            },
        }
        print(f"[Client_1] 启动第 {next_round} 轮，发送给 Client_{self.next_id}")
        self._send_to_next(next_payload)

    def _send_to_next(self, payload):
        payload_bytes = pickle.dumps(payload)
        deadline = time.time() + 30
        last_error = None

        while time.time() < deadline and not self.stop_event.is_set():
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.connect((self.host, self.next_port))
                    send_msg(sock, payload_bytes)
                print(
                    f"[Client_{self.client_id}] 已发送 {payload.get('type')} "
                    f"到 Client_{self.next_id} | Payload: {len(payload_bytes) / 1024:.2f} KB"
                )
                return
            except OSError as e:
                last_error = e
                time.sleep(1)

        raise ConnectionError(
            f"连接 Client_{self.next_id}({self.host}:{self.next_port}) 失败: {last_error}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="去中心化环状联邦学习客户端")
    parser.add_argument("client_id", type=int, help="客户端ID: 1,2,3")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--base-port", type=int, default=DEFAULT_BASE_PORT)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--bootstrap", action="store_true", help="只给 Client_1 使用，负责启动环")
    parser.add_argument("--delay-round", type=int, default=-1, help="模拟弱网轮次；0 表示每轮")
    parser.add_argument("--delay-seconds", type=float, default=0.0, help="发送前延迟秒数")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.client_id < 1 or args.client_id > NUM_CLIENTS:
        print(f"错误: 客户端ID必须在 1-{NUM_CLIENTS} 之间")
        raise SystemExit(1)
    if args.bootstrap and args.client_id != 1:
        print("错误: bootstrap 节点固定为 Client_1")
        raise SystemExit(1)

    client = DecentralizedRingClient(
        client_id=args.client_id,
        host=args.host,
        base_port=args.base_port,
        rounds=args.rounds,
        bootstrap=args.bootstrap,
        delay_round=args.delay_round,
        delay_seconds=args.delay_seconds,
    )
    client.start()
