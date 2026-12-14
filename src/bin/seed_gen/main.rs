mod common;
mod easy;
mod extra_easy;
mod extra_hard;
mod extra_medium;
mod fourier_easy;
mod fourier_hard;
mod fourier_medium;
mod hard;
mod medium;

use std::path::Path;

fn main() {
    println!("Genererer og verifiserer 180 oppgaver på tvers av alle 17 kategorier...");

    let easy_probs = easy::generate_easy();
    assert_eq!(easy_probs.len(), 20, "Forventet 20 enkle komprimeringsoppgaver");
    let easy_tests: usize = easy_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 enkle komprimeringsoppgaver generert og kryssverifisert ({} tester).", easy_tests);

    let med_probs = medium::generate_medium();
    assert_eq!(med_probs.len(), 20, "Forventet 20 middels komprimeringsoppgaver");
    let med_tests: usize = med_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 middels komprimeringsoppgaver generert og kryssverifisert ({} tester).", med_tests);

    let hard_probs = hard::generate_hard();
    assert_eq!(hard_probs.len(), 20, "Forventet 20 vanskelige komprimeringsoppgaver");
    let hard_tests: usize = hard_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 vanskelige komprimeringsoppgaver generert og kryssverifisert ({} tester).", hard_tests);

    let fe_probs = fourier_easy::generate_fourier_easy();
    assert_eq!(fe_probs.len(), 20, "Forventet 20 enkle Fourier/FFT/Wavelet/DWT-oppgaver");
    let fe_tests: usize = fe_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 enkle Fourier/FFT/Wavelet/DWT-oppgaver generert og kryssverifisert ({} tester).", fe_tests);

    let fm_probs = fourier_medium::generate_fourier_medium();
    assert_eq!(fm_probs.len(), 20, "Forventet 20 middels Fourier/FFT/Wavelet/DWT-oppgaver");
    let fm_tests: usize = fm_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 middels Fourier/FFT/Wavelet/DWT-oppgaver generert og kryssverifisert ({} tester).", fm_tests);

    let fh_probs = fourier_hard::generate_fourier_hard();
    assert_eq!(fh_probs.len(), 20, "Forventet 20 vanskelige Fourier/FFT/Wavelet/DWT-oppgaver");
    let fh_tests: usize = fh_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 vanskelige Fourier/FFT/Wavelet/DWT-oppgaver generert og kryssverifisert ({} tester).", fh_tests);

    let xe_probs = extra_easy::generate_extra_easy();
    assert_eq!(xe_probs.len(), 20, "Forventet 20 ekstra enkle oppgaver");
    let xe_tests: usize = xe_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 ekstra enkle oppgaver generert og kryssverifisert ({} tester).", xe_tests);

    let xm_probs = extra_medium::generate_extra_medium();
    assert_eq!(xm_probs.len(), 20, "Forventet 20 ekstra middels oppgaver");
    let xm_tests: usize = xm_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 ekstra middels oppgaver generert og kryssverifisert ({} tester).", xm_tests);

    let xh_probs = extra_hard::generate_extra_hard();
    assert_eq!(xh_probs.len(), 20, "Forventet 20 ekstra vanskelige oppgaver");
    let xh_tests: usize = xh_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 ekstra vanskelige oppgaver generert og kryssverifisert ({} tester).", xh_tests);

    let out_dir = Path::new("seed_data");
    std::fs::create_dir_all(out_dir).expect("Klarte ikke opprette seed_data");

    let outputs: &[(&str, &Vec<common::SeedProblem>)] = &[
        ("problems_easy.json", &easy_probs),
        ("problems_medium.json", &med_probs),
        ("problems_hard.json", &hard_probs),
        ("problems_fourier_easy.json", &fe_probs),
        ("problems_fourier_medium.json", &fm_probs),
        ("problems_fourier_hard.json", &fh_probs),
        ("problems_extra_easy.json", &xe_probs),
        ("problems_extra_medium.json", &xm_probs),
        ("problems_extra_hard.json", &xh_probs),
    ];

    for (filename, probs) in outputs {
        std::fs::write(
            out_dir.join(filename),
            serde_json::to_string(probs).unwrap(),
        )
        .unwrap_or_else(|e| panic!("Kunne ikke skrive {}: {}", filename, e));
    }

    let total_tests =
        easy_tests + med_tests + hard_tests + fe_tests + fm_tests + fh_tests + xe_tests + xm_tests + xh_tests;
    println!(
        "FERDIG! Totalt 180 AI-genererte oppgaver og {} verifiserte tester skrevet til seed_data/.",
        total_tests
    );
}
