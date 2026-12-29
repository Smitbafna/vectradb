use vectradb::collection::collection::Collection;
use vectradb::hnsw::HnswConfig;
use vectradb::vector::Vector;

#[test]
fn test_collection_basic_operations() {
    let mut config = HnswConfig::default();
    let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

    let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
    collection.insert(v1).unwrap();
    collection.insert(v2).unwrap();

    assert_eq!(collection.len(), 2);
    assert!(!collection.is_empty());
    assert!(collection.get(1).is_some());
    assert!(collection.get(2).is_some());
    assert!(collection.get(3).is_none());
}

#[test]
fn test_collection_insert_and_get() {
    let mut config = HnswConfig::default();
    let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

    let v = Vector::new(42, vec![1.0, 2.0, 3.0]).unwrap();
    collection.insert(v).unwrap();

    assert_eq!(collection.get(42).unwrap().id(), 42);
    assert_eq!(collection.get(42).unwrap().values(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn test_collection_rebuild_index() {
    let mut config = HnswConfig::default();
    let mut collection = Collection::new("test".to_string(), 3, config).unwrap();

    let v1 = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    let v2 = Vector::new(2, vec![4.0, 5.0, 6.0]).unwrap();
    collection.insert(v1).unwrap();
    collection.insert(v2).unwrap();

    collection.rebuild_index().unwrap();

    assert_eq!(collection.len(), 2);
    let query = Vector::new(1, vec![1.0, 2.0, 3.0]).unwrap();
    let results = collection.search(&query, 2).unwrap();
    assert_eq!(results.len(), 2);
}
