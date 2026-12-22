//! Rust declarations for the C API of the typed XLA FFI, and the function table that the
//! interpreter passes to a handler.
//!
//! A handler of an `ffi_call` equation is native code that expects the structures in the header
//! `xla/ffi/api/c_api.h`, which `jax.ffi.include_dir()` returns. The structures in this module
//! have the same layout as in this header. A test compares the size of each structure with the
//! size that a C compiler computes for the header. The module contains only the declarations and
//! the functions in `Api`, so that `primitives::ffi_call` can create call frames without a
//! dependency on XLA.

use std::{
    alloc::{Layout, alloc, dealloc},
    ffi::{CStr, CString, c_char, c_int, c_void},
    ptr::{null, null_mut},
    sync::atomic::{AtomicI64, Ordering},
};

/// Error code of `XLA_FFI_Error_Code`: an argument is not valid.
pub const ERROR_CODE_INVALID_ARGUMENT: c_int = 3;
/// Error code of `XLA_FFI_Error_Code`: the operation is not available.
pub const ERROR_CODE_UNIMPLEMENTED: c_int = 12;
/// Error code of `XLA_FFI_Error_Code`: the operation failed inside the handler or the interpreter.
pub const ERROR_CODE_INTERNAL: c_int = 13;

/// Argument type of `XLA_FFI_ArgType` and return type of `XLA_FFI_RetType`: a buffer.
pub const BUFFER_TYPE: c_int = 1;

/// Attribute type of `XLA_FFI_AttrType`: a one-dimensional array.
pub const ATTRIBUTE_TYPE_ARRAY: c_int = 1;
/// Attribute type of `XLA_FFI_AttrType`: a dictionary.
pub const ATTRIBUTE_TYPE_DICTIONARY: c_int = 2;
/// Attribute type of `XLA_FFI_AttrType`: a scalar.
pub const ATTRIBUTE_TYPE_SCALAR: c_int = 3;
/// Attribute type of `XLA_FFI_AttrType`: a string.
pub const ATTRIBUTE_TYPE_STRING: c_int = 4;

/// Execution stage of `XLA_FFI_ExecutionStage` in which a handler computes its results.
pub const EXECUTION_STAGE_EXECUTE: c_int = 3;

/// The version of the C API that the function table implements.
pub const API_MAJOR_VERSION: c_int = 0;
/// The minor version of the C API that the function table implements.
pub const API_MINOR_VERSION: c_int = 3;

/// `XLA_FFI_Extension_Base`, the header of the structures that can have extensions.
#[repr(C)]
#[derive(Debug)]
pub struct ExtensionBase {
    pub struct_size: usize,
    pub extension_type: c_int,
    pub next: *mut ExtensionBase,
}

/// `XLA_FFI_Api_Version`, the version of the C API.
#[repr(C)]
#[derive(Debug)]
pub struct ApiVersion {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub major_version: c_int,
    pub minor_version: c_int,
}

/// `XLA_FFI_Error`, an error that a handler returns or that a function in `Api` returns.
///
/// A handler receives only a pointer to it, so the fields are private.
#[derive(Debug)]
pub struct Error {
    /// The code in `XLA_FFI_Error_Code`.
    code: c_int,
    /// The message, which `error_get_message` returns as a C string.
    message: CString,
}

impl Error {
    /// Create an error with the code and the message, and return a pointer that the receiver of
    /// the error must pass to `error_destroy`. A zero byte in the message ends the message.
    pub fn create(code: c_int, message: &str) -> *mut Error {
        let end = message.find('\0').unwrap_or(message.len());
        // The message contains no zero byte up to `end`, so the conversion cannot fail.
        let message = CString::new(&message[..end]).unwrap_or_default();
        Box::into_raw(Box::new(Error { code, message }))
    }

    /// Return the code and the message of the error and destroy the error.
    ///
    /// # Safety
    ///
    /// `error` must be a pointer from `Error::create`, and the caller must not use it again.
    pub unsafe fn consume(error: *mut Error) -> (c_int, String) {
        // SAFETY: The caller guarantees that the pointer comes from `Error::create`.
        let error = unsafe { Box::from_raw(error) };
        (error.code, error.message.to_string_lossy().into_owned())
    }
}

/// `XLA_FFI_Buffer`, the description of an array that a handler reads or writes.
#[repr(C)]
#[derive(Debug)]
pub struct Buffer {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub dtype: c_int,
    pub data: *mut c_void,
    pub rank: i64,
    pub dims: *mut i64,
}

/// `XLA_FFI_ByteSpan`, a string without a terminating zero byte.
#[repr(C)]
#[derive(Debug)]
pub struct ByteSpan {
    pub ptr: *const c_char,
    pub len: usize,
}

/// `XLA_FFI_Scalar`, the value of a scalar attribute.
#[repr(C)]
#[derive(Debug)]
pub struct Scalar {
    pub dtype: c_int,
    pub value: *mut c_void,
}

/// `XLA_FFI_Array`, the value of an array attribute.
#[repr(C)]
#[derive(Debug)]
pub struct Array {
    pub dtype: c_int,
    pub size: usize,
    pub data: *mut c_void,
}

/// `XLA_FFI_Args`, the buffers that a handler reads.
#[repr(C)]
#[derive(Debug)]
pub struct Args {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub size: i64,
    pub types: *mut c_int,
    pub args: *mut *mut c_void,
}

/// `XLA_FFI_Rets`, the buffers that a handler writes.
#[repr(C)]
#[derive(Debug)]
pub struct Rets {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub size: i64,
    pub types: *mut c_int,
    pub rets: *mut *mut c_void,
}

/// `XLA_FFI_Attrs`, the named attributes of a call. The value of a dictionary attribute has this
/// type as well.
#[repr(C)]
#[derive(Debug)]
pub struct Attrs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub size: i64,
    pub types: *mut c_int,
    pub names: *mut *mut ByteSpan,
    pub attrs: *mut *mut c_void,
}

/// `XLA_FFI_CallFrame`, the single argument of a handler.
#[repr(C)]
#[derive(Debug)]
pub struct CallFrame {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub api: *const Api,
    pub context: *mut c_void,
    pub stage: c_int,
    pub args: Args,
    pub rets: Rets,
    pub attrs: Attrs,
    pub future: *mut c_void,
}

/// `XLA_FFI_Handler`, a function that computes the results of one call.
pub type Handler = unsafe extern "C" fn(*mut CallFrame) -> *mut Error;

/// A function in `Api` that takes one structure with the arguments of the call.
type ApiFunction<Arguments> = unsafe extern "C" fn(*mut Arguments) -> *mut Error;

/// `XLA_FFI_Error_Create_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct ErrorCreateArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub message: *const c_char,
    pub error_code: c_int,
}

/// `XLA_FFI_Error_GetMessage_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct ErrorGetMessageArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub error: *mut Error,
    pub message: *const c_char,
}

/// `XLA_FFI_Error_Destroy_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct ErrorDestroyArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub error: *mut Error,
}

/// `XLA_FFI_TypeId`, the identifier that a handler registers for a type of its own.
#[repr(C)]
#[derive(Debug)]
pub struct TypeId {
    pub type_id: i64,
}

/// `XLA_FFI_Type_Register_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct TypeRegisterArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub name: ByteSpan,
    pub type_id: *mut TypeId,
    pub type_info: *const c_void,
}

/// `XLA_FFI_DeviceMemory_Allocate_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct DeviceMemoryAllocateArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub context: *mut c_void,
    pub size: usize,
    pub alignment: usize,
    pub data: *mut c_void,
}

/// `XLA_FFI_DeviceMemory_Free_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct DeviceMemoryFreeArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub context: *mut c_void,
    pub size: usize,
    pub data: *mut c_void,
}

/// `XLA_FFI_ThreadPool_Schedule_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct ThreadPoolScheduleArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub context: *mut c_void,
    pub task: unsafe extern "C" fn(*mut c_void),
    pub data: *mut c_void,
}

/// `XLA_FFI_ThreadPool_NumThreads_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct ThreadPoolNumThreadsArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub context: *mut c_void,
    pub num_threads: *mut i64,
}

/// `XLA_FFI_RunId_Get_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct RunIdGetArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub context: *mut c_void,
    pub run_id: i64,
}

/// `XLA_FFI_DeviceOrdinal_Get_Args`.
#[repr(C)]
#[derive(Debug)]
pub struct DeviceOrdinalGetArgs {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub context: *mut c_void,
    pub device_ordinal: i32,
}

/// `XLA_FFI_Api`, the table of functions that a handler can call.
///
/// The fields appear in the order of the header. A function that the interpreter does not
/// implement returns an error with the code `UNIMPLEMENTED`.
#[repr(C)]
#[derive(Debug)]
pub struct Api {
    pub struct_size: usize,
    pub extension_start: *mut ExtensionBase,
    pub api_version: ApiVersion,
    pub internal_api: *const c_void,
    pub error_create: ApiFunction<ErrorCreateArgs>,
    pub error_get_message: unsafe extern "C" fn(*mut ErrorGetMessageArgs),
    pub error_destroy: unsafe extern "C" fn(*mut ErrorDestroyArgs),
    pub handler_register: ApiFunction<c_void>,
    pub stream_get: ApiFunction<c_void>,
    pub type_register: ApiFunction<TypeRegisterArgs>,
    pub execution_context_get: ApiFunction<c_void>,
    pub state_set: ApiFunction<c_void>,
    pub state_get: ApiFunction<c_void>,
    pub device_memory_allocate: ApiFunction<DeviceMemoryAllocateArgs>,
    pub device_memory_free: ApiFunction<DeviceMemoryFreeArgs>,
    pub thread_pool_schedule: ApiFunction<ThreadPoolScheduleArgs>,
    pub thread_pool_num_threads: ApiFunction<ThreadPoolNumThreadsArgs>,
    pub future_create: ApiFunction<c_void>,
    pub future_set_available: ApiFunction<c_void>,
    pub future_set_error: ApiFunction<c_void>,
    pub run_id_get: ApiFunction<RunIdGetArgs>,
    pub device_ordinal_get: ApiFunction<DeviceOrdinalGetArgs>,
}

// SAFETY: The table is immutable, and its pointers are null or point to functions.
unsafe impl Sync for Api {}

/// The table that the interpreter passes to each handler.
pub static API: Api = Api {
    struct_size: size_of::<Api>(),
    extension_start: null_mut(),
    api_version: ApiVersion {
        struct_size: size_of::<ApiVersion>(),
        extension_start: null_mut(),
        major_version: API_MAJOR_VERSION,
        minor_version: API_MINOR_VERSION,
    },
    internal_api: null(),
    error_create,
    error_get_message,
    error_destroy,
    handler_register: unavailable_handler_register,
    stream_get: unavailable_stream_get,
    type_register,
    execution_context_get: unavailable_execution_context_get,
    state_set: unavailable_state_set,
    state_get: unavailable_state_get,
    device_memory_allocate,
    device_memory_free,
    thread_pool_schedule,
    thread_pool_num_threads,
    future_create: unavailable_future_create,
    future_set_available: unavailable_future_set_available,
    future_set_error: unavailable_future_set_error,
    run_id_get,
    device_ordinal_get,
};

/// Define a function for the table that returns an error with the code `UNIMPLEMENTED` and a
/// message that names the function of the C API.
macro_rules! define_unavailable_function {
    ($($name:ident: $c_name:literal;)*) => {
        $(
            /// Return an error that states that the C API function is not available.
            unsafe extern "C" fn $name(_arguments: *mut c_void) -> *mut Error {
                Error::create(
                    ERROR_CODE_UNIMPLEMENTED,
                    concat!("The function `", $c_name, "` is not available in oxijax."),
                )
            }
        )*
    };
}

define_unavailable_function! {
    unavailable_handler_register: "XLA_FFI_Handler_Register";
    unavailable_stream_get: "XLA_FFI_Stream_Get";
    unavailable_execution_context_get: "XLA_FFI_ExecutionContext_Get";
    unavailable_state_set: "XLA_FFI_State_Set";
    unavailable_state_get: "XLA_FFI_State_Get";
    unavailable_future_create: "XLA_FFI_Future_Create";
    unavailable_future_set_available: "XLA_FFI_Future_SetAvailable";
    unavailable_future_set_error: "XLA_FFI_Future_SetError";
}

/// `XLA_FFI_Error_Create`: create an error with a code and a message.
///
/// # Safety
///
/// `arguments` must point to a valid `ErrorCreateArgs` with a message that ends with a zero byte.
unsafe extern "C" fn error_create(arguments: *mut ErrorCreateArgs) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments and the message are valid.
    let (code, message) = unsafe {
        let arguments = &*arguments;
        (arguments.error_code, CStr::from_ptr(arguments.message))
    };
    Error::create(code, &message.to_string_lossy())
}

/// `XLA_FFI_Error_GetMessage`: return the message of an error. The message is valid until the
/// error is destroyed.
///
/// # Safety
///
/// `arguments` must point to a valid `ErrorGetMessageArgs` with an error that is not destroyed.
unsafe extern "C" fn error_get_message(arguments: *mut ErrorGetMessageArgs) {
    // SAFETY: The caller guarantees that the arguments and the error are valid.
    unsafe {
        let arguments = &mut *arguments;
        arguments.message = (*arguments.error).message.as_ptr();
    }
}

/// `XLA_FFI_Error_Destroy`: destroy an error.
///
/// # Safety
///
/// `arguments` must point to a valid `ErrorDestroyArgs` with an error that is not destroyed.
unsafe extern "C" fn error_destroy(arguments: *mut ErrorDestroyArgs) {
    // SAFETY: The caller guarantees that the arguments and the error are valid.
    drop(unsafe { Box::from_raw((*arguments).error) });
}

/// The next identifier that `type_register` assigns.
static NEXT_TYPE_ID: AtomicI64 = AtomicI64::new(1);

/// `XLA_FFI_Type_Register`: assign an identifier to a type, if the type has none.
///
/// # Safety
///
/// `arguments` must point to a valid `TypeRegisterArgs` with a valid `type_id`.
unsafe extern "C" fn type_register(arguments: *mut TypeRegisterArgs) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments and the identifier are valid.
    unsafe {
        let type_id = &mut *(*arguments).type_id;
        if type_id.type_id == 0 {
            type_id.type_id = NEXT_TYPE_ID.fetch_add(1, Ordering::Relaxed);
        }
    }
    null_mut()
}

/// The smallest alignment of the memory that `device_memory_allocate` returns. A block also
/// stores its layout in the memory before the returned pointer, so the alignment is at least the
/// size of two integers.
const MINIMUM_ALIGNMENT: usize = 16;

/// `XLA_FFI_DeviceMemory_Allocate`: allocate scratch memory. The block starts with a header that
/// contains the layout, because `device_memory_free` receives only the pointer and the size.
///
/// # Safety
///
/// `arguments` must point to a valid `DeviceMemoryAllocateArgs`.
unsafe extern "C" fn device_memory_allocate(
    arguments: *mut DeviceMemoryAllocateArgs,
) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments are valid.
    let arguments = unsafe { &mut *arguments };
    let alignment = arguments.alignment.max(MINIMUM_ALIGNMENT);
    // The header occupies `alignment` bytes, so the pointer that the handler receives keeps the
    // alignment that the handler requested.
    let layout = alignment
        .checked_add(arguments.size)
        .and_then(|total| Layout::from_size_align(total, alignment.next_power_of_two()).ok());
    let Some(layout) = layout else {
        return Error::create(
            ERROR_CODE_INVALID_ARGUMENT,
            "The size or the alignment of the memory is not valid.",
        );
    };
    // SAFETY: The layout has a non-zero size, because the header has at least 16 bytes. The
    // header contains the layout, and the pointer after the header has the alignment.
    unsafe {
        let block = alloc(layout);
        if block.is_null() {
            return Error::create(
                ERROR_CODE_INTERNAL,
                "The memory for the handler is not available.",
            );
        }
        let data = block.add(layout.align());
        data.cast::<usize>().sub(1).write(layout.size());
        data.cast::<usize>().sub(2).write(layout.align());
        arguments.data = data.cast();
    }
    null_mut()
}

/// `XLA_FFI_DeviceMemory_Free`: free memory from `device_memory_allocate`.
///
/// # Safety
///
/// `arguments` must point to a valid `DeviceMemoryFreeArgs` with a pointer from
/// `device_memory_allocate`.
unsafe extern "C" fn device_memory_free(arguments: *mut DeviceMemoryFreeArgs) -> *mut Error {
    // SAFETY: The caller guarantees that the pointer comes from `device_memory_allocate`, so the
    // header before the pointer contains the layout of the block.
    unsafe {
        let data = (*arguments).data.cast::<u8>();
        let size = data.cast::<usize>().sub(1).read();
        let alignment = data.cast::<usize>().sub(2).read();
        let layout = Layout::from_size_align_unchecked(size, alignment);
        dealloc(data.sub(alignment), layout);
    }
    null_mut()
}

/// A pointer that is sent to the thread of a task.
struct TaskData(*mut c_void);

// SAFETY: The handler that schedules the task is responsible for the data, as in XLA.
unsafe impl Send for TaskData {}

/// `XLA_FFI_ThreadPool_Schedule`: run a task on a thread of the global `rayon` pool.
///
/// # Safety
///
/// `arguments` must point to a valid `ThreadPoolScheduleArgs`. The task must be safe to call on
/// another thread.
unsafe extern "C" fn thread_pool_schedule(arguments: *mut ThreadPoolScheduleArgs) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments are valid.
    let (task, data) = unsafe { ((*arguments).task, TaskData((*arguments).data)) };
    rayon::spawn(move || {
        let data = data;
        // SAFETY: The caller guarantees that the task is safe to call with its data.
        unsafe { task(data.0) }
    });
    null_mut()
}

/// `XLA_FFI_ThreadPool_NumThreads`: return the number of threads in the global `rayon` pool.
///
/// # Safety
///
/// `arguments` must point to a valid `ThreadPoolNumThreadsArgs` with a valid `num_threads`.
unsafe extern "C" fn thread_pool_num_threads(
    arguments: *mut ThreadPoolNumThreadsArgs,
) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments are valid.
    unsafe { *(*arguments).num_threads = rayon::current_num_threads() as i64 };
    null_mut()
}

/// `XLA_FFI_RunId_Get`: return the identifier of the run, which is always zero because the
/// interpreter has no runs.
///
/// # Safety
///
/// `arguments` must point to a valid `RunIdGetArgs`.
unsafe extern "C" fn run_id_get(arguments: *mut RunIdGetArgs) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments are valid.
    unsafe { (*arguments).run_id = 0 };
    null_mut()
}

/// `XLA_FFI_DeviceOrdinal_Get`: return the ordinal of the device, which is always zero because
/// the interpreter has one CPU device.
///
/// # Safety
///
/// `arguments` must point to a valid `DeviceOrdinalGetArgs`.
unsafe extern "C" fn device_ordinal_get(arguments: *mut DeviceOrdinalGetArgs) -> *mut Error {
    // SAFETY: The caller guarantees that the arguments are valid.
    unsafe { (*arguments).device_ordinal = 0 };
    null_mut()
}

#[cfg(test)]
mod tests {
    //! Tests for the C API declarations and the function table.

    use std::ffi::CStr;
    use std::sync::mpsc;

    use super::{
        API, API_MAJOR_VERSION, API_MINOR_VERSION, ATTRIBUTE_TYPE_ARRAY, ATTRIBUTE_TYPE_DICTIONARY,
        ATTRIBUTE_TYPE_SCALAR, ATTRIBUTE_TYPE_STRING, Api, ApiVersion, Args, Array, Attrs,
        BUFFER_TYPE, Buffer, ByteSpan, CallFrame, DeviceMemoryAllocateArgs, DeviceMemoryFreeArgs,
        DeviceOrdinalGetArgs, ERROR_CODE_INTERNAL, ERROR_CODE_INVALID_ARGUMENT,
        ERROR_CODE_UNIMPLEMENTED, EXECUTION_STAGE_EXECUTE, Error, ErrorCreateArgs,
        ErrorDestroyArgs, ErrorGetMessageArgs, ExtensionBase, Handler, MINIMUM_ALIGNMENT, Rets,
        RunIdGetArgs, Scalar, ThreadPoolNumThreadsArgs, ThreadPoolScheduleArgs, TypeId,
        TypeRegisterArgs, c_int, c_void, null, null_mut,
    };

    /// Return the message of an error and destroy the error.
    fn consume_message(error: *mut Error) -> (c_int, String) {
        assert!(!error.is_null());
        // SAFETY: The pointer comes from a function in the table, and the test uses it once.
        unsafe { Error::consume(error) }
    }

    /// The structures have the sizes that the compiler of the header `c_api.h` computes on a
    /// platform with 64 bit pointers.
    #[test]
    #[cfg(target_pointer_width = "64")]
    fn structures_have_the_sizes_of_the_header() {
        assert_eq!(size_of::<ExtensionBase>(), 24);
        assert_eq!(size_of::<ApiVersion>(), 24);
        assert_eq!(size_of::<Buffer>(), 48);
        assert_eq!(size_of::<ByteSpan>(), 16);
        assert_eq!(size_of::<Scalar>(), 16);
        assert_eq!(size_of::<Array>(), 24);
        assert_eq!(size_of::<Args>(), 40);
        assert_eq!(size_of::<Rets>(), 40);
        assert_eq!(size_of::<Attrs>(), 48);
        assert_eq!(size_of::<CallFrame>(), 176);
        assert_eq!(size_of::<ErrorCreateArgs>(), 32);
        assert_eq!(size_of::<ErrorGetMessageArgs>(), 32);
        assert_eq!(size_of::<ErrorDestroyArgs>(), 24);
        assert_eq!(size_of::<TypeId>(), 8);
        assert_eq!(size_of::<TypeRegisterArgs>(), 48);
        assert_eq!(size_of::<DeviceMemoryAllocateArgs>(), 48);
        assert_eq!(size_of::<DeviceMemoryFreeArgs>(), 40);
        assert_eq!(size_of::<ThreadPoolScheduleArgs>(), 40);
        assert_eq!(size_of::<ThreadPoolNumThreadsArgs>(), 32);
        assert_eq!(size_of::<RunIdGetArgs>(), 32);
        assert_eq!(size_of::<DeviceOrdinalGetArgs>(), 32);
        assert_eq!(size_of::<Api>(), 192);
    }

    /// `Error::create` ends the message at the first zero byte, and `Error::consume` returns the
    /// code and the message.
    #[test]
    fn error_create_and_consume_return_code_and_message() {
        let error = Error::create(ERROR_CODE_INTERNAL, "first\0second");
        assert_eq!(
            consume_message(error),
            (ERROR_CODE_INTERNAL, "first".to_owned())
        );
    }

    /// The table has the version of the header and a size that includes all functions.
    #[test]
    fn api_has_version_and_size() {
        assert_eq!(API.struct_size, size_of::<Api>());
        assert_eq!(API.api_version.major_version, API_MAJOR_VERSION);
        assert_eq!(API.api_version.minor_version, API_MINOR_VERSION);
    }

    /// The error functions in the table create an error, read its message and destroy it.
    #[test]
    fn error_functions_create_read_and_destroy() {
        let message = c"The message.";
        let mut create = ErrorCreateArgs {
            struct_size: size_of::<ErrorCreateArgs>(),
            extension_start: null_mut(),
            message: message.as_ptr(),
            error_code: ERROR_CODE_INVALID_ARGUMENT,
        };
        // SAFETY: The arguments are valid, and the error is destroyed once.
        unsafe {
            let error = (API.error_create)(&mut create);
            let mut get = ErrorGetMessageArgs {
                struct_size: size_of::<ErrorGetMessageArgs>(),
                extension_start: null_mut(),
                error,
                message: null(),
            };
            (API.error_get_message)(&mut get);
            assert_eq!(CStr::from_ptr(get.message), message);
            let mut destroy = ErrorDestroyArgs {
                struct_size: size_of::<ErrorDestroyArgs>(),
                extension_start: null_mut(),
                error,
            };
            (API.error_destroy)(&mut destroy);
        }
    }

    /// The functions that the interpreter does not implement return an error with the code
    /// `UNIMPLEMENTED` that names the function.
    #[test]
    fn unavailable_functions_return_unimplemented_errors() {
        let functions = [
            (API.handler_register, "XLA_FFI_Handler_Register"),
            (API.stream_get, "XLA_FFI_Stream_Get"),
            (API.execution_context_get, "XLA_FFI_ExecutionContext_Get"),
            (API.state_set, "XLA_FFI_State_Set"),
            (API.state_get, "XLA_FFI_State_Get"),
            (API.future_create, "XLA_FFI_Future_Create"),
            (API.future_set_available, "XLA_FFI_Future_SetAvailable"),
            (API.future_set_error, "XLA_FFI_Future_SetError"),
        ];
        for (function, name) in functions {
            // SAFETY: The unavailable functions ignore their argument.
            let error = unsafe { function(null_mut()) };
            let (code, message) = consume_message(error);
            assert_eq!(code, ERROR_CODE_UNIMPLEMENTED);
            assert!(message.contains(name), "{message}");
        }
    }

    /// `type_register` assigns a new identifier to a type without one and keeps the identifier of
    /// a registered type.
    #[test]
    fn type_register_assigns_identifier_once() {
        let mut type_id = TypeId { type_id: 0 };
        let mut arguments = TypeRegisterArgs {
            struct_size: size_of::<TypeRegisterArgs>(),
            extension_start: null_mut(),
            name: ByteSpan {
                ptr: null(),
                len: 0,
            },
            type_id: &mut type_id,
            type_info: null(),
        };
        // SAFETY: The arguments are valid.
        unsafe { assert!((API.type_register)(&mut arguments).is_null()) };
        let assigned = type_id.type_id;
        assert!(assigned > 0);
        // SAFETY: The arguments are valid.
        unsafe { assert!((API.type_register)(&mut arguments).is_null()) };
        assert_eq!(type_id.type_id, assigned);
    }

    /// `device_memory_allocate` returns aligned memory that `device_memory_free` releases, and
    /// returns an error for a size that is too large.
    #[test]
    fn device_memory_functions_allocate_and_free() {
        for (size, alignment) in [(100, 0), (7, 64), (0, 16)] {
            let mut allocate = DeviceMemoryAllocateArgs {
                struct_size: size_of::<DeviceMemoryAllocateArgs>(),
                extension_start: null_mut(),
                context: null_mut(),
                size,
                alignment,
                data: null_mut(),
            };
            // SAFETY: The arguments are valid, and the memory is freed once.
            unsafe {
                assert!((API.device_memory_allocate)(&mut allocate).is_null());
                let address = allocate.data as usize;
                assert!(address.is_multiple_of(alignment.max(MINIMUM_ALIGNMENT)));
                allocate.data.cast::<u8>().write_bytes(1, size);
                let mut free = DeviceMemoryFreeArgs {
                    struct_size: size_of::<DeviceMemoryFreeArgs>(),
                    extension_start: null_mut(),
                    context: null_mut(),
                    size,
                    data: allocate.data,
                };
                assert!((API.device_memory_free)(&mut free).is_null());
            }
        }
        let mut too_large = DeviceMemoryAllocateArgs {
            struct_size: size_of::<DeviceMemoryAllocateArgs>(),
            extension_start: null_mut(),
            context: null_mut(),
            size: usize::MAX,
            alignment: 16,
            data: null_mut(),
        };
        // SAFETY: The arguments are valid.
        let error = unsafe { (API.device_memory_allocate)(&mut too_large) };
        assert_eq!(consume_message(error).0, ERROR_CODE_INVALID_ARGUMENT);
        too_large.size = isize::MAX as usize - 64;
        // SAFETY: The arguments are valid. The allocator rejects a block that is too large.
        let error = unsafe { (API.device_memory_allocate)(&mut too_large) };
        assert_eq!(consume_message(error).0, ERROR_CODE_INTERNAL);
    }

    /// `thread_pool_schedule` runs the task with its data, and `thread_pool_num_threads` returns
    /// a positive number.
    #[test]
    fn thread_pool_functions_run_tasks_and_count_threads() {
        unsafe extern "C" fn send_value(data: *mut c_void) {
            // SAFETY: The test passes a pointer to a boxed sender and does not use it again.
            let sender = unsafe { Box::from_raw(data.cast::<mpsc::Sender<i64>>()) };
            sender.send(42).unwrap();
        }

        let (sender, receiver) = mpsc::channel::<i64>();
        let mut schedule = ThreadPoolScheduleArgs {
            struct_size: size_of::<ThreadPoolScheduleArgs>(),
            extension_start: null_mut(),
            context: null_mut(),
            task: send_value,
            data: Box::into_raw(Box::new(sender)).cast(),
        };
        // SAFETY: The arguments are valid, and the task owns its data.
        unsafe { assert!((API.thread_pool_schedule)(&mut schedule).is_null()) };
        assert_eq!(receiver.recv().unwrap(), 42);

        let mut count = 0i64;
        let mut arguments = ThreadPoolNumThreadsArgs {
            struct_size: size_of::<ThreadPoolNumThreadsArgs>(),
            extension_start: null_mut(),
            context: null_mut(),
            num_threads: &mut count,
        };
        // SAFETY: The arguments are valid.
        unsafe { assert!((API.thread_pool_num_threads)(&mut arguments).is_null()) };
        assert!(count > 0);
    }

    /// `run_id_get` and `device_ordinal_get` return zero.
    #[test]
    fn run_id_and_device_ordinal_are_zero() {
        let mut run = RunIdGetArgs {
            struct_size: size_of::<RunIdGetArgs>(),
            extension_start: null_mut(),
            context: null_mut(),
            run_id: 5,
        };
        let mut device = DeviceOrdinalGetArgs {
            struct_size: size_of::<DeviceOrdinalGetArgs>(),
            extension_start: null_mut(),
            context: null_mut(),
            device_ordinal: 5,
        };
        // SAFETY: The arguments are valid.
        unsafe {
            assert!((API.run_id_get)(&mut run).is_null());
            assert!((API.device_ordinal_get)(&mut device).is_null());
        }
        assert_eq!((run.run_id, device.device_ordinal), (0, 0));
    }

    /// The constants for the types of arguments, results and attributes and for the execution
    /// stage have the values of the header.
    #[test]
    fn constants_have_the_values_of_the_header() {
        assert_eq!(BUFFER_TYPE, 1);
        assert_eq!(ATTRIBUTE_TYPE_ARRAY, 1);
        assert_eq!(ATTRIBUTE_TYPE_DICTIONARY, 2);
        assert_eq!(ATTRIBUTE_TYPE_SCALAR, 3);
        assert_eq!(ATTRIBUTE_TYPE_STRING, 4);
        assert_eq!(EXECUTION_STAGE_EXECUTE, 3);
    }

    /// A function with the signature `Handler` can return an error that `Error::consume` reads.
    #[test]
    fn handler_returns_an_error_or_null() {
        unsafe extern "C" fn failing_handler(_frame: *mut CallFrame) -> *mut Error {
            Error::create(ERROR_CODE_INTERNAL, "failed")
        }

        let handler: Handler = failing_handler;
        // SAFETY: The handler ignores the frame.
        let error = unsafe { handler(null_mut()) };
        assert_eq!(
            consume_message(error),
            (ERROR_CODE_INTERNAL, "failed".to_owned())
        );
    }
}
