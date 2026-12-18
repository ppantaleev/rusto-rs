/// Kolesat probe: what does the page orientation classifier say, and does a lower threshold help.
/// args: det rec dict orient threshold image...
use rusto::{DetectTextResult, ImageSource, InitializeConfig, OcrRunOptions, OrientClassifier, OrientConfig, RustO};
use rusto_core::Mat;
use std::error::Error;
fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<String> = std::env::args().collect();
    let thr: f32 = a[5].parse()?;
    let config = InitializeConfig::ppv5(&a[1], &a[2], &a[3]).with_orientation_threshold(&a[4], thr);
    let mut ocr = RustO::initialize(config)?;
    let mut orient_cfg = OrientConfig::default(a[4].clone().into());
    orient_cfg.confidence_threshold = thr;
    orient_cfg.orient_thresh = thr;
    let mut classifier = OrientClassifier::new(orient_cfg)?;
    for img_path in &a[6..] {
        let img = image::open(img_path)?;
        let out = classifier.classify(&Mat::new(img))?;
        println!("{}: classifier says {:?} conf {:.3}", img_path.rsplit('/').next().unwrap(), out.orientation, out.confidence);
        let result = ocr.detect_text(&ImageSource::Path(img_path.into()),
            &OcrRunOptions { orientation_detection: Some(true), ..Default::default() })?;
        if let DetectTextResult::Structured(results) = result {
            let n = results.len();
            let chars: usize = results.iter().map(|r| r.text.chars().count()).sum();
            let first = results.first().map(|r| r.text.chars().take(60).collect::<String>()).unwrap_or_default();
            println!("   -> {} lines, {} chars, first: {:?}", n, chars, first);
        }
    }
    Ok(())
}
