pub fn print_progress_bar(i: i64, total: i64, label: &str, bar_width: i64) -> String {
    if total <= 0 {
        return String::new();
    }

    let i_plus_one = i as i128 + 1;
    let fraction = 1.0_f64.min((i_plus_one as f64) / (total as f64));
    let percent = 100.0_f64 * fraction;
    let filled = ((bar_width as f64) * fraction).trunc() as i64;

    let filled_count = filled.max(0) as usize;
    let unfilled_count = ((bar_width as i128) - (filled as i128)).max(0) as usize;

    let bar = format!(
        "{}{}",
        "█".repeat(filled_count),
        "░".repeat(unfilled_count)
    );

    let mut text = format!(
        "\r### {}: |{}| {:5.1}% ({}/{})",
        label, bar, percent, i_plus_one, total
    );

    if i_plus_one >= total as i128 {
        text.push('\n');
    }

    text
}
