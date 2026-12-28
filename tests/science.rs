use lvmdap_rs::{gas::*, moments::*, preparation::*, rng::*, spectra::*, stellar::*, C};
use nalgebra::{DMatrix, DVector};
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10 * (1. + b.abs()), "{a} versus {b}")
}
#[test]
fn seeded_measurement() {
    let g: Vec<_> = (-100..=100)
        .map(|x| 10. * (-0.5 * (x as f64 / 2.).powi(2)).exp())
        .collect();
    let s = Spectrum {
        gas: &g,
        crval: 6463.,
        cdelt: 1.,
        errors: Some(&[0.1; 201]),
        continuum: Some(&[5.; 201]),
        mask: None,
        continuum_error: None,
    };
    let opt = Settings {
        width_fwhm: 2.,
        draws: 30,
        ..Default::default()
    };
    let m = momana_spec_wave_corrected(s, 6563., 0., 2., opt, &mut Generator::new(216)).unwrap();
    for (a, b) in m.0.into_iter().zip([
        50.13248524194638,
        0.,
        91.35657585092655,
        -10.02649704838928,
        0.67773578559287,
        2.34163475073269,
        5.00036007906476,
        0.13554715711857,
    ]) {
        close(a, b)
    }
    close(m.catalogue(6563.)[2], 1.999960944012911);
    close(m.catalogue(6563.)[6], m.0[6] * 6563. / C);
    let mut mask = [false; 201];
    mask[100] = true;
    let s = Spectrum {
        mask: Some(&mask),
        ..s
    };
    let m = momana_spec_wave_corrected(s, 6563., 0., 2., opt, &mut Generator::new(216)).unwrap();
    assert!(m.0.iter().all(|v| v.is_nan()));
    let a = momana_spec_wave_corrected(
        s,
        6563.,
        0.,
        2.,
        Settings {
            analytic: true,
            ..opt
        },
        &mut Generator::new(216),
    )
    .unwrap();
    assert!(a.0[4].is_finite() && a.0[0].is_nan());
    assert!(momana_spec_wave_corrected(s, 6563., 0., -2., opt, &mut Generator::new(216)).is_err());
}
#[test]
fn fiber_rng() {
    assert_eq!(fiber_seed(216, 1, 37), 778441272)
}
#[test]
fn bounds() {
    let a = DMatrix::from_row_slice(3, 2, &[1., 0., 0., 1., 1., 1.]);
    let y = DVector::from_row_slice(&[2., -1., 1.]);
    let (x, active) = bounded_coefficients(&a, &y, &[0., 0.]).unwrap();
    close(x[0], 1.5);
    close(x[1], 0.);
    assert_eq!(active, [false, true]);
    close(coefficient_covariance(&a).unwrap()[(0, 1)], -1. / 3.);
    assert!(coefficient_covariance(&DMatrix::from_element(5, 2, 1.)).is_none());
    assert_eq!(flags_for_flux(8., 0., 5., true), 1);
}
#[test]
fn aperture_and_groups() {
    assert_eq!(
        blend_groups(&[20., 1., 3.], &[1.; 3], 1.),
        vec![vec![1, 2], vec![0]]
    );
    let w = [1., 2., 3., 5.];
    let win = group_window(&w, &[(2., 1.)], 1.);
    let (f, e) = aperture(&w, &[1.; 4], &[2.; 4], &[false; 4], &win);
    close(f, 3.5);
    close(e, 17f64.sqrt());
    close(gas_sigma_max_intrinsic_kms(6563., 0.8, 100., None), 100.);
}
#[test]
fn foreground_and_binning() {
    let (c, e, n) = neighbor_statistics(&[10., 99., 12.], &[true; 3], Some(&[0., 1., 0.]));
    close(c, 11.);
    close(e, 1.4826 / 2f64.sqrt());
    assert_eq!(n, 2);
    let p = Pixel {
        flux: 10.,
        ivar: 4.,
        lsf: 1.,
        mask: false,
        sky: 2.,
    };
    let b = bin_pixel(&[p, Pixel { mask: true, ..p }], 3);
    close(b.flux, 15.);
    close(b.ivar, 4. / 2.25);
    assert!(b.mask);
}
#[test]
fn isolated_spikes() {
    let wave: Vec<_> = (0..61).map(|i| i as f64).collect();
    let mut f = [0.; 61];
    f[10] = 80.;
    f[32] = -80.;
    f[33] = -79.;
    let m = detect_lvm_artifacts(
        &f,
        &[1.; 61],
        &wave,
        &[1.6; 61],
        &[false; 61],
        Default::default(),
    )
    .unwrap();
    assert!(m[10] && m[32] && m[33]);
    assert_eq!(m.iter().filter(|v| **v).count(), 3)
}
#[test]
fn transformations() {
    let w: Vec<_> = (0..100).map(|v| 4000. + v as f64).collect();
    for inst in [None, Some(0.9)] {
        for f in shift_convolve(&w, &w, &[2.; 100], 0.001, 2., inst).unwrap() {
            close(f, 2.)
        }
    }
    let y: Vec<_> = w.iter().map(|v| v * 1.1 + 4.).collect();
    for (a, b) in median_spline(&w, &y, 5.).iter().zip(y) {
        close(*a, b)
    }
    close(
        calzetti_extlaw(6300., 4.05),
        1. + 2.659 / 4.05 * (-1.857 + 1.04 * 10000. / 6300.),
    );
    let (_, p) = wls_invmat(&[1., 3., 5.], &[vec![1.; 3], vec![0., 1., 2.]], None).unwrap();
    close(p[0], 1.);
    close(p[1], 2.)
}
#[test]
fn parabola_and_ccf() {
    let p = parabola(&[0., 1., 2.], &[2., 1., 2.], 10).unwrap();
    close(p.value, 1.);
    close(p.error, 0.1f64.sqrt());
    assert!(!p.edge);
    let (c, s, p) = main_lobe(&[-1., 0., 1.], &[0.5, 1., 0.5]);
    close(c, 0.);
    close(s, 0.5f64.sqrt());
    close(p, 1.);
}

#[test]
fn signed_blend_and_fixed_velocity() {
    use lvmdap_rs::catalogue::*;
    let lines = [
        Transition {
            rest: 5002.,
            blended: true,
            mc: true,
        },
        Transition {
            rest: 5000.,
            blended: true,
            mc: true,
        },
    ];
    let mut gas = vec![];
    for i in 0..801 {
        let w = 4900. + i as f64 / 4.;
        let profile =
            |c: f64| (-0.5 * ((w - c) / 0.9).powi(2)).exp() / (0.9 * std::f64::consts::TAU.sqrt());
        gas.push(20. * profile(5000.) - 3. * profile(5002.));
    }
    let s = Spectrum {
        gas: &gas,
        crval: 4900.,
        cdelt: 0.25,
        errors: Some(&[0.1; 801]),
        mask: None,
        continuum: Some(&[2.; 801]),
        continuum_error: None,
    };
    for fixed in [true, false] {
        for refit in [true, false] {
            let cfg = Config {
                velocity: 0.,
                sigma: 1.,
                velocity_range: 60.,
                fixed,
                refit,
                options: Settings {
                    draws: 10,
                    ..Default::default()
                },
            };
            let out = measure_catalogue(s, &lines, cfg, &mut Generator::new(216)).unwrap();
            for (r, expected) in out.iter().zip([-3., 20.]) {
                assert_eq!(r.method, Method::Blend);
                assert!((r.data[0] - expected).abs() < 1e-6);
                assert!((r.data[2] - 0.9).abs() < 1e-6);
                assert!((r.data[3] + expected / 2.).abs() < 1e-6);
                assert!(r.data[4] > 0.);
                assert_eq!(r.data[5].is_nan(), fixed);
            }
        }
    }
}
