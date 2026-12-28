//! Render `plot_spectra_ax` (src/plot_spectra_ax.rs) from a TSV: the first column is the wavelength, every other
//! column one spectrum (lines starting with '#' skipped; the first '#' line may name the columns, tab-separated).
//!
//! usage: lvmdap-plot-spectra IN.tsv OUT.svg TITLE [YMIN YMAX]
use lvmdap_rs::plot_spectra_ax::{plot_spectra_ax, PerSpec, SpectraAxOpts};

fn main() {
    lvmdap_rs::version::exit_if_requested();
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 4 && a.len() != 6 {
        eprintln!("usage: lvmdap-plot-spectra IN.tsv OUT.svg TITLE [YMIN YMAX]");
        std::process::exit(2);
    }
    let text = std::fs::read_to_string(&a[1]).expect("read tsv");
    let mut names: Option<Vec<String>> = None;
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        if let Some(h) = l.strip_prefix('#') {
            if names.is_none() {
                names = Some(h.split('\t').map(|s| s.trim().to_string()).collect());
            }
            continue;
        }
        let v: Vec<f64> = l.split('\t').map(|x| x.trim().parse::<f64>().expect("number")).collect();
        if cols.is_empty() { cols = vec![Vec::new(); v.len()]; }
        for (c, x) in cols.iter_mut().zip(v) { c.push(x); }
    }
    let wave = cols.remove(0);
    let labels = names.map(|n| n.into_iter().skip(1).collect::<Vec<_>>());
    let o = SpectraAxOpts { title: a[3].clone(), labels_list: labels, lw: PerSpec::One(1.0),
                            ylim: if a.len() == 6 { Some((a[4].parse().unwrap(), a[5].parse().unwrap())) } else { None },
                            ..SpectraAxOpts::default() };
    let svg = plot_spectra_ax(&[wave], &cols, &o, "wavelength [Å]", "flux").expect("plot");
    std::fs::write(&a[2], svg).expect("write svg");
}
