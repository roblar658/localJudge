mod common;
mod easy;
mod hard;
mod medium;

use std::path::Path;

fn main() {
    println!("Genererer og verifiserer 60 komprimeringsoppgaver...");

    let easy_probs = easy::generate_easy();
    assert_eq!(easy_probs.len(), 20, "Forventet 20 enkle oppgaver");
    let easy_tests: usize = easy_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 enkle oppgaver generert og kryssverifisert ({} tester).", easy_tests);

    let med_probs = medium::generate_medium();
    assert_eq!(med_probs.len(), 20, "Forventet 20 middels oppgaver");
    let med_tests: usize = med_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 middels oppgaver generert og kryssverifisert ({} tester).", med_tests);

    let hard_probs = hard::generate_hard();
    assert_eq!(hard_probs.len(), 20, "Forventet 20 vanskelige oppgaver");
    let hard_tests: usize = hard_probs.iter().map(|p| p.tests.len()).sum();
    println!("  [OK] 20 vanskelige oppgaver generert og kryssverifisert ({} tester).", hard_tests);

    let out_dir = Path::new("seed_data");
    std::fs::create_dir_all(out_dir).expect("Klarte ikke opprette seed_data");

    std::fs::write(
        out_dir.join("problems_easy.json"),
        serde_json::to_string(&easy_probs).unwrap(),
    )
    .expect("Kunne ikke skrive problems_easy.json");

    std::fs::write(
        out_dir.join("problems_medium.json"),
        serde_json::to_string(&med_probs).unwrap(),
    )
    .expect("Kunne ikke skrive problems_medium.json");

    std::fs::write(
        out_dir.join("problems_hard.json"),
        serde_json::to_string(&hard_probs).unwrap(),
    )
    .expect("Kunne ikke skrive problems_hard.json");

    let total_tests = easy_tests + med_tests + hard_tests;
    println!(
        "FERDIG! Totalt 60 AI-genererte komprimeringsoppgaver og {} verifiserte tester skrevet til seed_data/.",
        total_tests
    );
}
