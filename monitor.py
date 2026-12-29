import time

class NetworkMonitor:
    def __init__(self):
        self.timers = {}

    def start_timer(self, label):
        """开始计时"""
        self.timers[label] = time.perf_counter()

    def stop_timer(self, label):
        """结束计时并返回耗时（秒）"""
        start = self.timers.get(label)
        if start is None:
            return 0.0
        return time.perf_counter() - start

    @staticmethod
    def get_payload_size_kb(data_bytes):
        """计算 Payload 大小 (KB)"""
        return len(data_bytes) / 1024.0

    @staticmethod
    def log_broadcast(round_num, payload_size_kb, latency):
        """打印广播日志"""
        print(f"[Round {round_num}] [广播] 成功发送全局模型 | Payload: {payload_size_kb:.2f} KB | 耗时: {latency:.4f}s")

    @staticmethod
    def log_receive(round_num, client_id, payload_size_kb, latency):
        """打印接收日志"""
        print(f"[Round {round_num}] [接收] 收到 Client_{client_id} 更新 | Payload: {payload_size_kb:.2f} KB | 耗时: {latency:.4f}s")

    @staticmethod
    def log_accuracy(round_num, accuracy):
        """打印并记录准确率"""
        print(f"[Round {round_num}] [评估] 当前全局模型准确率: {accuracy * 100:.2f}%")
        # 顺便把数据存入本地，方便最后画图
        with open("training_log.txt", "a") as f:
            f.write(f"{round_num},{accuracy}\n")
