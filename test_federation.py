import socket
import threading
import unittest

import torch

from server import FederatedServer
from tcp_utils import recv_msg, send_msg


class ProtocolTests(unittest.TestCase):
    def test_messages(self):
        left, right = socket.socketpair()
        with left, right:
            send_msg(left, b"first")
            send_msg(left, b"second")
            self.assertEqual(recv_msg(right), b"first")
            self.assertEqual(recv_msg(right), b"second")

    def test_truncated_header(self):
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b"abc")
            left.shutdown(socket.SHUT_WR)
            with self.assertRaises(ConnectionError):
                recv_msg(right)

    def test_missing_client(self):
        server = FederatedServer.__new__(FederatedServer)
        server.lock = threading.Lock()
        server.global_model = torch.nn.Linear(1, 1, bias=False)
        server.global_weights = server.global_model.state_dict()
        server.client_sizes = {1: 1, 2: 3, 3: 100}
        server.client_weights = {i: {"weight": torch.tensor([[val]])}
                                 for i, val in [(1, 2.), (2, 6.)]}
        self.assertTrue(server.federated_aggregate())
        self.assertAlmostEqual(server.global_model.weight.item(), 5.)
        server.client_weights.clear()
        self.assertFalse(server.federated_aggregate())
