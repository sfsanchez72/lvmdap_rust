pub fn component_schema(cols: &[&str]) -> String {
    const HA: &str = "Halpha_6562.85";

    for suffix in ["C01", "c01"] {
        for field in ["vel", "flux"] {
            let candidate = format!("{}_{}_best_{}", field, HA, suffix);
            if cols.iter().any(|&col| col == candidate.as_str()) {
                return suffix.to_string();
            }
        }
    }

    String::new()
}
