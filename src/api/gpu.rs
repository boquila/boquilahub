use super::bq::{BQModel, Ep, ort_err};
use anyhow::{Result, bail, ensure};
use ort::editor::{Graph, Model, Node, ONNX_DOMAIN, Opset};
use ort::session::{Session, builder::SessionBuilder};
use ort::value::{Outlet, Shape, SymbolicDimensions, Tensor, TensorElementType, ValueType};

/// Run a small computation on the same GPU provider as `serve` and return
/// the adapter name and backend. No model files or global model slots are used.
pub fn check_gpu() -> Result<String> {
    let ep = Ep::gpu();
    ensure!(
        ep != Ep::Cpu,
        "requires a build with WebGPU or CUDA support"
    );
    let builder = BQModel::session_builder(ep)?
        .with_disable_cpu_fallback()
        .map_err(ort_err)?;
    match (ep, check_square(&builder)?) {
        #[cfg(feature = "webgpu")]
        (Ep::WebGPU, session) => Ok(format!("{} (WebGPU)", webgpu_adapter(&session)?)),
        #[cfg(feature = "cuda")]
        (Ep::Cuda, _) => Ok(format!("{} (CUDA)", cuda_adapter()?)),
        _ => bail!("no GPU provider configured"),
    }
}

fn check_square(builder: &SessionBuilder) -> Result<Session> {
    let vector = ValueType::Tensor {
        ty: TensorElementType::Float32,
        shape: Shape::new([2]),
        dimension_symbols: SymbolicDimensions::empty(1),
    };
    let mut graph = Graph::new()?;
    graph.set_inputs([Outlet::new("x", vector.clone())])?;
    graph.set_outputs([Outlet::new("y", vector)])?;
    graph.add_node(Node::new(
        "Mul",
        ONNX_DOMAIN,
        "square",
        ["x", "x"],
        ["y"],
        [],
    )?)?;
    let mut model = Model::new([Opset::new(ONNX_DOMAIN, 13)?])?;
    model.set_graph(graph)?;
    let mut session = model.into_session(builder)?;
    let input = Tensor::from_array(([2], vec![2.0_f32, -3.0]))?;
    let outputs = session.run(ort::inputs![input])?;
    let (_, values) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(values == [4.0, 9.0], "incorrect GPU compute result");
    drop(outputs);
    Ok(session)
}

#[cfg(feature = "webgpu")]
fn webgpu_adapter(session: &Session) -> Result<String> {
    use ort::{AsPointer, sys::OrtHardwareDeviceType};
    use std::ffi::CStr;

    // The Rust wrapper doesn't expose the device assigned to the graph output.
    // The graph has one output. ORT owns the device and strings for the session's lifetime.
    let api = ort::api();
    unsafe {
        let mut device = std::ptr::null();
        ort::Error::result_from_status((api.SessionGetEpDeviceForOutputs)(
            session.ptr(),
            &mut device,
            1,
        ))?;
        ensure!(!device.is_null(), "could not identify the WebGPU adapter");
        let hardware = (api.EpDevice_Device)(device);
        ensure!(!hardware.is_null(), "missing WebGPU hardware information");
        ensure!(
            (api.HardwareDevice_Type)(hardware) == OrtHardwareDeviceType::OrtHardwareDeviceType_GPU,
            "WebGPU selected a software adapter"
        );
        let metadata = (api.HardwareDevice_Metadata)(hardware);
        if !metadata.is_null() {
            let name = (api.GetKeyValue)(metadata, c"Description".as_ptr());
            if !name.is_null() {
                return Ok(CStr::from_ptr(name).to_string_lossy().trim().to_owned());
            }
        }
        let vendor = (api.HardwareDevice_Vendor)(hardware);
        ensure!(!vendor.is_null(), "missing WebGPU adapter name");
        Ok(CStr::from_ptr(vendor).to_string_lossy().into_owned())
    }
}

#[cfg(feature = "cuda")]
fn cuda_adapter() -> Result<String> {
    use std::ffi::{CStr, c_char};

    // CUDA doesn't expose an ORT output device. Its default provider uses
    // ordinal zero in the driver's visible device list, including any remapping.
    let library = if cfg!(windows) {
        "nvcuda.dll"
    } else {
        "libcuda.so.1"
    };
    let mut name = [0u8; 256];
    // The successful session has initialized the CUDA driver. Both symbols
    // follow the CUDA driver API and the name buffer lives through the call.
    unsafe {
        let driver = libloading::Library::new(library)?;
        let get = driver.get::<unsafe extern "system" fn(*mut i32, i32) -> i32>(b"cuDeviceGet")?;
        let get_name = driver
            .get::<unsafe extern "system" fn(*mut c_char, i32, i32) -> i32>(b"cuDeviceGetName")?;
        let mut device = 0;
        ensure!(
            get(&mut device, 0) == 0,
            "could not identify the CUDA device"
        );
        ensure!(
            get_name(name.as_mut_ptr().cast(), name.len() as i32, device) == 0,
            "could not read the CUDA device name"
        );
    }
    Ok(CStr::from_bytes_until_nul(&name)?
        .to_string_lossy()
        .into_owned())
}

#[test]
fn square_graph_runs_on_cpu() -> Result<()> {
    check_square(&BQModel::session_builder(Ep::Cpu)?)?;
    Ok(())
}
