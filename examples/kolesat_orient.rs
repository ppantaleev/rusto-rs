/// Kolesat probe: v5 det + cyrillic rec with optional cls and page orientation.
/// args: det rec dict cls orient image [--no-cls] [--no-orient]
use rusto::{DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, RustO};
use std::error::Error;
fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().collect();
    let use_cls = !a.iter().any(|x| x == "--no-cls");
    let use_orient = !a.iter().any(|x| x == "--no-orient");
    let mut config = InitializeConfig::ppv5(&a[1], &a[2], &a[3]);
    if use_cls { config = config.with_cls(&a[4]); }
    if use_orient { config = config.with_orientation(&a[5]); }
    let mut ocr = RustO::initialize(config)?;
    let t = std::time::Instant::now();
    let result = ocr.detect_text(
        &ImageSource::Path(a[6].clone().into()),
        &OcrRunOptions { line_classification: Some(use_cls), orientation_detection: Some(use_orient), ..Default::default() },
    )?;
    eprintln!("elapsed {:?}", t.elapsed());
    if let DetectTextResult::Structured(results) = result {
        for r in results { println!("{}\t{:.3}", r.text, r.score); }
    }
    Ok(())
}
