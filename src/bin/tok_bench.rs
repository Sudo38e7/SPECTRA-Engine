use cudarc::driver::CudaContext;
use spectra::tok::dequant::{Int4Layer, TokDequant};

fn main() -> Result<(), String> {
    let path = std::env::args()
        .nth(1)
        .ok_or("usage: tok_bench <layer.int4>")?;
    let layer = Int4Layer::load_from_file(&path)?;
    let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
    let eng = TokDequant::new(ctx)?;
    let (b, host) = eng.bench(&layer, 20)?;
    let v = eng.verify(&layer, &host)?;

    println!("numel={} group={}", layer.numel, layer.group_size);
    println!(
        "verify: mismatches={} max_abs_err={:.3e} mean_abs_err={:.3e}",
        v.mismatches, v.max_abs_err, v.mean_abs_err
    );
    println!(
        "htod:   {:.2} ms ({:.1} MB, {:.2} GB/s)",
        b.htod_ms,
        b.htod_bytes as f64 / 1e6,
        b.htod_bytes as f64 / b.htod_ms / 1e6
    );
    println!("kernel: {:.3} ms (avg of {})", b.kernel_ms, b.iters);
    println!(
        "dtoh:   {:.2} ms ({:.1} MB) [только для верификации]",
        b.dtoh_ms,
        b.dtoh_bytes as f64 / 1e6
    );

    if v.mismatches != 0 {
        eprintln!("FAIL: dequant mismatch");
        std::process::exit(1);
    }
    Ok(())
}
