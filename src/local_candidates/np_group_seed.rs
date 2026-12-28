pub fn np_group_seed(strong: &[bool], flags: &[bool]) -> Vec<i64> {
    let any_s = strong.iter().copied().any(|value| value);

    if (any_s && !strong.iter().copied().all(|value| value))
        || flags.iter().copied().any(|value| value)
    {
        if any_s {
            strong
                .iter()
                .enumerate()
                .map(|(index, &value)| (value && !flags[index]) as i64)
                .collect()
        } else {
            flags.iter().map(|&value| (!value) as i64).collect()
        }
    } else {
        vec![0; strong.len()]
    }
}
