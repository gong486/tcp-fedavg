# Federated CNN Training over TCP

Three local clients train a small convolutional network on separate MNIST partitions. A coordinator broadcasts weights, receives updates concurrently and averages them by the number of examples represented in each update. A second mode passes the model around a three-node ring.

The [archived central run](training_results.json) reached **99.28%** on the local test split after five communication rounds with two local epochs per round. These are single-machine, multi-process measurements from a team project.

| Round | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local test accuracy | 98.35% | 98.88% | 98.98% | 99.12% | 99.28% |

## What happens when a client is late?

A full model update can span many socket reads. [Message framing](tcp_utils.py) prefixes the payload with an eight-byte length and reads until the entire frame arrives. The [coordinator](server.py) computes the aggregation denominator using only clients that returned an update. A missing client therefore has no weight in the current round.

The [tests](test_federation.py) exercise consecutive messages, a disconnected sender and sample-weighted averaging with a missing client. They run without model files or a training dataset.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

## Local experiment

Run only in a trusted, isolated local environment. The original protocol uses Python pickle for model exchange and assumes trusted peers. Keep all processes on loopback. Never expose these sockets to external clients or load untrusted data.

Provide `client1_data.pt`, `client2_data.pt`, `client3_data.pt` and `test_data.pt` in the project directory. Each file can contain a dictionary with float image tensors under `images` and integer class labels under `labels`. The data partitions are excluded. Synthetic fallback data cannot reproduce the recorded accuracy.

Start the server first, then launch each client in a separate terminal.

```bash
python server.py
python client.py 1
python client.py 2
python client.py 3
```

See [client.py](client.py) for delay injection and [monitor.py](monitor.py) for timing. The [ring client](decentralized_client.py) runs separately from the coordinator. Start clients 2 and 3 before starting client 1 with `--bootstrap`. The ring forwards an updated model sequentially, so the centralized FedAvg scores above do not describe that mode.
