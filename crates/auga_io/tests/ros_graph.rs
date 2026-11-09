#![cfg(feature = "ros")]
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    reason = "test fixtures assert transport contracts"
)]

use std::collections::BTreeSet;
use std::time::Duration;

use auga_io::ext_depth::session_config;
use auga_io::ros::transport::{
    POINT_CLOUD2, RosSession, RosTopic, SourceTimestamp, TransportError, node_liveliness_key,
    publisher_liveliness_key,
};
use zenoh::Wait;

fn graph(session: &RosSession) -> BTreeSet<String> {
    let replies = session
        .zenoh()
        .liveliness()
        .get("@ros2_lv/**")
        .timeout(Duration::from_millis(100))
        .wait()
        .unwrap();
    let mut keys = BTreeSet::new();
    while let Ok(reply) = replies.recv() {
        keys.insert(reply.result().unwrap().key_expr().as_str().to_owned());
    }
    keys
}

fn assert_graph(session: &RosSession, expected: &[String]) {
    let expected = expected.iter().cloned().collect::<BTreeSet<_>>();
    for _ in 0..30 {
        if graph(session) == expected {
            return;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(graph(session), expected);
}

fn observer() -> (RosSession, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let endpoint = format!("tcp/127.0.0.1:{port}");
    let session = RosSession::open(
        session_config("peer", &[], std::slice::from_ref(&endpoint)).unwrap(),
        0,
    )
    .unwrap();
    (session, endpoint)
}

#[test]
fn graph_lifecycle_ids_and_legacy_sample_bytes() {
    let (observer, endpoint) = observer();
    let topic = RosTopic::new(0, "/auga/cloud", POINT_CLOUD2).unwrap();
    let subscriber = observer
        .zenoh()
        .declare_subscriber(topic.key_expr())
        .wait()
        .unwrap();
    let mut samples = Vec::new();
    // Reopen with the same fixed zenoh id and declaration order: the plain
    // and node APIs must produce byte-identical GIDs, data and attachments.
    for with_graph in [false, true] {
        let mut config = session_config("peer", std::slice::from_ref(&endpoint), &[]).unwrap();
        config.insert_json5("id", "\"abcd1234\"").unwrap();
        let producer = RosSession::open(config, 0).unwrap();
        assert_graph(&observer, &[]);
        let node = with_graph.then(|| producer.declare_node("auga_test").unwrap());
        let mut publisher = node
            .as_ref()
            .map_or_else(|| producer.declare(&topic), |node| node.declare(&topic))
            .unwrap();
        let node_key = node_liveliness_key(0, "abcd1234", 0, "auga_test").unwrap();
        let pub_key = publisher_liveliness_key("abcd1234", 0, 1, "auga_test", &topic).unwrap();
        if with_graph {
            assert_graph(&observer, &[node_key.clone(), pub_key.clone()]);
        } else {
            assert_graph(&observer, &[]);
        }
        // Wait for subscriber propagation without consuming a ROS declaration
        // or sequence number, then send exactly one byte-pinned sample.
        publisher.set_source_timestamp(SourceTimestamp::Fixed(123456789));
        let matching = producer
            .zenoh()
            .declare_publisher(topic.key_expr())
            .wait()
            .unwrap();
        for _ in 0..100 {
            if matching.matching_status().wait().unwrap().matching() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matching.matching_status().wait().unwrap().matching());
        publisher
            .publish_encoded_blocking(vec![0, 1, 0, 0, 42])
            .unwrap();
        assert!(publisher.drain(Duration::from_secs(2)));
        let sample = subscriber
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .unwrap();
        samples.push((
            sample.key_expr().to_string(),
            sample.payload().to_bytes().into_owned(),
            sample.attachment().unwrap().to_bytes().into_owned(),
        ));

        if let Some(node) = &node {
            let second = node.declare(&topic).unwrap();
            let second_key =
                publisher_liveliness_key("abcd1234", 0, 2, "auga_test", &topic).unwrap();
            assert_graph(&observer, &[node_key.clone(), pub_key.clone(), second_key]);
            drop(second);
            assert_graph(&observer, &[node_key.clone(), pub_key]);
            // Session clones allocate distinct node ids; each node starts
            // its own entity ids at one and owns exactly its own tokens.
            let other = producer.clone().declare_node("other").unwrap();
            let other_pub = other.declare(&topic).unwrap();
            let other_key = node_liveliness_key(0, "abcd1234", 1, "other").unwrap();
            let other_pub_key =
                publisher_liveliness_key("abcd1234", 1, 1, "other", &topic).unwrap();
            assert_graph(
                &observer,
                &[
                    node_key.clone(),
                    publisher_liveliness_key("abcd1234", 0, 1, "auga_test", &topic).unwrap(),
                    other_key,
                    other_pub_key,
                ],
            );
            drop(other_pub);
            drop(other);
            assert!(matches!(
                node.declare(&RosTopic::new(1, "/wrong_domain", POINT_CLOUD2).unwrap()),
                Err(TransportError::Declare { .. })
            ));
        }
        assert_eq!(publisher.finish().unwrap(), 1);
        if with_graph {
            assert_graph(&observer, &[node_key]);
        }
        drop(node);
        assert_graph(&observer, &[]);
        drop(matching);
        producer.close().unwrap();
    }
    assert_eq!(samples.len(), 2);
    assert_eq!(samples.first(), samples.last());
    assert_eq!(samples.first().unwrap().1, [0, 1, 0, 0, 42]);

    let producer = RosSession::open(session_config("peer", &[endpoint], &[]).unwrap(), 0).unwrap();
    assert!(matches!(
        producer.declare_node("/bad"),
        Err(TransportError::InvalidNodeName)
    ));
    let node = producer.declare_node("close_test").unwrap();
    let publisher = node.declare(&topic).unwrap();
    let zid = producer.zenoh().zid().to_string();
    assert_graph(
        &observer,
        &[
            node_liveliness_key(0, &zid, 0, "close_test").unwrap(),
            publisher_liveliness_key(&zid, 0, 1, "close_test", &topic).unwrap(),
        ],
    );
    producer.close().unwrap();
    assert_graph(&observer, &[]);
    drop(publisher);
    drop(node);
    drop(subscriber);
    observer.close().unwrap();
}
