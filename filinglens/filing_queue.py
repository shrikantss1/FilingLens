"""The queue of filings waiting to be ingested, on Kafka.

Messages are keyed by the company's CIK, so all filings of one company go to the same partition and are handled
one after another by the same worker: an original and its amendment can never be processed at the same moment.
Delivery is at least once: a worker commits a message only after the filing is done, so a crash makes the message
come again, and processing a filing twice is harmless (same chunk ids, registry statuses).
"""
import json
import os
import time

from confluent_kafka import Consumer, Producer
from confluent_kafka.admin import AdminClient, NewTopic

TOPIC = "filings.discovered"
FAILED_TOPIC = "filings.failed"
FILING_KEYS = ("accession", "cik", "company", "ticker", "form", "period_end", "filing_date", "accepted_at", "document")


def bootstrap():
    return os.environ.get("KAFKA_BOOTSTRAP", "localhost:9092")


def ensure_topics(topics):
    """Create the topics (a dict of name to number of partitions) that do not exist yet."""
    admin = AdminClient({"bootstrap.servers": bootstrap(), "broker.address.family": "v4"})
    existing = set(admin.list_topics(timeout=15).topics)
    new = [NewTopic(name, num_partitions=n, replication_factor=1) for name, n in topics.items() if name not in existing]
    for future in admin.create_topics(new).values():
        future.result()
    return [n.topic for n in new]


def make_producer():
    return Producer({"bootstrap.servers": bootstrap(), "broker.address.family": "v4", "enable.idempotence": True, "acks": "all", "linger.ms": 5})


def make_consumer(group, topic):
    """A consumer that commits only when told to, and gives a filing up to 30 minutes to finish."""
    consumer = Consumer({
        "bootstrap.servers": bootstrap(), "broker.address.family": "v4", "group.id": group, "enable.auto.commit": False,
        "auto.offset.reset": "earliest", "session.timeout.ms": 10_000, "max.poll.interval.ms": 1_800_000,
    })
    consumer.subscribe([topic])
    return consumer


def message(filing, **extra):
    """The JSON body for a filing: its registry fields, when it was queued, and anything else given."""
    body = {key: filing.get(key) for key in FILING_KEYS}
    body["queued_epoch"] = time.time()
    body.update(extra)
    return json.dumps(body)


def publish(producer, topic, filing, **extra):
    producer.produce(topic, key=str(filing["cik"]), value=message(filing, **extra))
    producer.poll(0)


def delete_topics(names):
    admin = AdminClient({"bootstrap.servers": bootstrap(), "broker.address.family": "v4"})
    for future in admin.delete_topics(list(names)).values():
        future.result()


def depth(group, topic):
    """How many messages on the topic the consumer group has not committed yet (waiting or being worked on)."""
    from confluent_kafka import TopicPartition

    consumer = Consumer({"bootstrap.servers": bootstrap(), "broker.address.family": "v4", "group.id": group,
                         "enable.auto.commit": False})
    try:
        partitions = consumer.list_topics(topic, timeout=15).topics[topic].partitions
        total = 0
        for tp in consumer.committed([TopicPartition(topic, p) for p in partitions], timeout=15):
            low, high = consumer.get_watermark_offsets(tp, timeout=15)
            total += high - (tp.offset if tp.offset >= 0 else low)
        return total
    finally:
        consumer.close()
