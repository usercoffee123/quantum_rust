//! Checked row-major GEMM calls into an installed LP64 OpenBLAS library.
use libloading::Library;
use std::{
    env,
    ffi::CStr,
    path::Path,
    sync::{Mutex, OnceLock},
};

const ROW_MAJOR: i32 = 101;
const NO_TRANSPOSE: i32 = 111;

type Gemm<T> = unsafe extern "C" fn(
    i32,
    i32,
    i32,
    i32,
    i32,
    i32,
    T,
    *const T,
    i32,
    *const T,
    i32,
    T,
    *mut T,
    i32,
);

pub struct OpenBlas {
    sgemm: Gemm<f32>,
    dgemm: Gemm<f64>,
    call_lock: Option<Mutex<()>>,
    _library: Library,
}

impl OpenBlas {
    /// Share the library selected by OPENBLAS_LIBRARY or a standard installation.
    pub fn shared() -> Result<&'static Self, &'static str> {
        static LIBRARY: OnceLock<Result<OpenBlas, String>> = OnceLock::new();
        LIBRARY
            .get_or_init(Self::load)
            .as_ref()
            .map_err(String::as_str)
    }

    fn load() -> Result<Self, String> {
        if let Some(path) = env::var_os("OPENBLAS_LIBRARY") {
            return Self::open(Path::new(&path));
        }
        let candidates = if cfg!(target_os = "macos") {
            &[
                "/opt/homebrew/opt/openblas/lib/libopenblas.dylib",
                "/usr/local/opt/openblas/lib/libopenblas.dylib",
                "libopenblas.0.dylib",
                "libopenblas.dylib",
            ][..]
        } else if cfg!(windows) {
            &["libopenblas.dll"][..]
        } else {
            &["libopenblas.so.0", "libopenblas.so"][..]
        };
        let mut errors = Vec::new();
        for path in candidates {
            match Self::open(Path::new(path)) {
                Ok(blas) => return Ok(blas),
                Err(error) => errors.push(error),
            }
        }
        Err(format!(
            "install LP64 OpenBLAS or set OPENBLAS_LIBRARY to its shared library ({})",
            errors.join("; ")
        ))
    }

    fn open(path: &Path) -> Result<Self, String> {
        let failure = |error: libloading::Error| format!("{}: {error}", path.display());
        // SAFETY: Use the process owner's selected or installed OpenBLAS library.
        // Check its integer ABI before calling the CBLAS functions and keep it loaded.
        unsafe {
            let library = Library::new(path).map_err(failure)?;
            let get_config = library
                .get::<unsafe extern "C" fn() -> *const std::ffi::c_char>(b"openblas_get_config")
                .map_err(failure)?;
            let config = get_config();
            if config.is_null()
                || CStr::from_ptr(config)
                    .to_bytes()
                    .split(|byte| byte.is_ascii_whitespace())
                    .any(|word| word == b"USE64BITINT")
            {
                return Err(format!("{}: expected LP64 OpenBLAS", path.display()));
            }
            let sgemm = *library.get(b"cblas_sgemm").map_err(failure)?;
            let dgemm = *library.get(b"cblas_dgemm").map_err(failure)?;
            let threading = library
                .get::<unsafe extern "C" fn() -> i32>(b"openblas_get_parallel")
                .map_err(failure)?;
            let set_threads = library
                .get::<unsafe extern "C" fn(i32)>(b"openblas_set_num_threads")
                .map_err(failure)?;
            // The simulator schedules tiles itself. Serialize calls to builds
            // whose sequential buffers or OpenMP runtime may be shared.
            let call_lock = (threading() != 1).then(|| Mutex::new(()));
            set_threads(1);
            Ok(Self {
                sgemm,
                dgemm,
                call_lock,
                _library: library,
            })
        }
    }

    pub fn sgemm(&self, input: &[f32], matrix: &[f32], output: &mut [f32], width: usize) {
        self.multiply(self.sgemm, input, matrix, output, width);
    }

    pub fn dgemm(&self, input: &[f64], matrix: &[f64], output: &mut [f64], width: usize) {
        self.multiply(self.dgemm, input, matrix, output, width);
    }

    fn multiply<T: From<u8>>(
        &self,
        gemm: Gemm<T>,
        input: &[T],
        matrix: &[T],
        output: &mut [T],
        width: usize,
    ) {
        assert!(width > 0 && width.checked_mul(width) == Some(matrix.len()));
        assert_eq!(input.len(), output.len());
        assert_eq!(input.len() % width, 0);
        let rows = i32::try_from(input.len() / width).unwrap();
        let width = i32::try_from(width).unwrap();
        if rows == 0 {
            return;
        }
        let _guard = self.call_lock.as_ref().map(|lock| lock.lock().unwrap());
        // SAFETY: Shapes and leading dimensions match the borrowed buffers.
        // The output borrow is exclusive and all buffers outlive the call.
        unsafe {
            gemm(
                ROW_MAJOR,
                NO_TRANSPOSE,
                NO_TRANSPOSE,
                rows,
                width,
                width,
                1.into(),
                input.as_ptr(),
                width,
                matrix.as_ptr(),
                width,
                0.into(),
                output.as_mut_ptr(),
                width,
            );
        }
    }
}
