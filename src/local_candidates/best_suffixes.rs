pub fn best_suffixes(compact: &str) -> (String, String) {
    if compact == "C01" {
        return ("_best_C01".to_string(), "_best_C02".to_string());
    }
    if !compact.is_empty() {
        ("_best_c01".to_string(), "_best_c02".to_string())
    } else {
        ("_best".to_string(), "_best_sec".to_string())
    }
}
