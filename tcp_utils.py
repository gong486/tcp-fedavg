import socket
import struct

def recv_exact(sock: socket.socket, n: int) -> bytes:
    """
    循环接收 n 个字节，直到收满或连接断开。
    返回 bytes，若连接提前断开则抛出异常。
    """
    data = b''
    while len(data) < n:
        chunk = sock.recv(n - len(data))
        if not chunk:   # 连接已关闭
            raise ConnectionError("Connection closed while receiving")
        data += chunk
    return data

def send_msg(sock: socket.socket, data: bytes):
    """
    发送消息：先发送 8 字节长度（网络字节序，大端），再发送数据体。
    """
    length = len(data)
    # 使用 '!Q' 表示 network byte order, unsigned long long (8 bytes)
    sock.sendall(struct.pack('!Q', length))
    sock.sendall(data)

def recv_msg(sock: socket.socket) -> bytes:
    """
    接收消息：先读取 8 字节长度，再根据长度读取完整数据体。
    """
    raw_len = recv_exact(sock, 8)
    length = struct.unpack('!Q', raw_len)[0]
    # 防御：限制最大消息大小（可选，防止恶意超大包）
    if length > 100 * 1024 * 1024:   # 100 MB 上限
        raise ValueError(f"Message too large: {length} bytes")
    return recv_exact(sock, length)
