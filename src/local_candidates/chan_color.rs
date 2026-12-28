pub fn chan_color(i: i64, name: &str) -> String {
    let pek_colors = [
        ("PEK_model", "magenta"),
        ("mod_pek_spec", "deeppink"),
        ("res_pek_spec", "mediumpurple"),
    ];
    
    for &(key, color) in &pek_colors {
        if key == name {
            return color.to_string();
        }
    }
    
    let channel_colors = [
        "black", "forestgreen", "red", "darkorange", "steelblue",
        "olive", "purple", "teal", "grey", "goldenrod"
    ];
    
    let idx = i.rem_euclid(10) as usize;
    channel_colors[idx].to_string()
}
