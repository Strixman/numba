/*
Threading layer on top of OpenMP.
*/

#include "../../_pymodule.h"
#ifdef _POSIX_C_SOURCE
#undef _POSIX_C_SOURCE
#endif
#ifdef _XOPEN_SOURCE
#undef _XOPEN_SOURCE
#endif
#include <omp.h>
#include <string.h>
#include <stdio.h>
#include "workqueue.h"
#include "gufunc_scheduler.h"

#ifdef _WIN32
#include <malloc.h>
#include <windows.h>
#include <psapi.h>
#else
#include <sys/types.h>
#include <unistd.h>
#include <signal.h>
#include <dlfcn.h>
#endif

#define _DEBUG 0
#define _DEBUG_FORK 0

// OpenMP vendor strings
#if defined(_MSC_VER)
#define _OMP_VENDOR "MS"
#elif defined(__clang__)
#define _OMP_VENDOR "Intel"
#elif defined(__GNUC__) // NOTE: clang also defines this, but it's checked above
#ifndef _WIN32
#define _NOT_FORKSAFE 1 // GNU OpenMP Not forksafe
#endif
#define _OMP_VENDOR "GNU"
#endif

#if defined(_NOT_FORKSAFE)
static pid_t parent_pid = 0; // 0 is not set, users can't own this anyway
#endif


#ifdef _MSC_VER
#define THREAD_LOCAL(ty) __declspec(thread) ty
#else
/* Non-standard C99 extension that's understood by gcc and clang */
#define THREAD_LOCAL(ty) __thread ty
#endif

// This is the number of threads that is default, it is set on initialisation of
// the threading backend via the launch_threads() call
static int _INIT_NUM_THREADS = -1;

// This is the per-thread thread mask, each thread can carry its own mask.
static THREAD_LOCAL(int) _TLS_num_threads = 0;

#ifdef NUMBA_OMP_CPU_GROUPS
// Device number of the CPU group that runs the parallel regions of a thread.
static const int _HOST = -1;
static const int _DEFAULT_GROUP = -2;
static int _default_group = _HOST;
static int _default_group_size = 0;
static THREAD_LOCAL(int) _TLS_group = _DEFAULT_GROUP;
static THREAD_LOCAL(int) _TLS_group_size = 0;

static int
get_cpu_group(void)
{
    return _TLS_group == _DEFAULT_GROUP ? _default_group : _TLS_group;
}

static int
get_cpu_group_size(void)
{
    return _TLS_group == _DEFAULT_GROUP ? _default_group_size : _TLS_group_size;
}

static void
set_cpu_group(int device, int size)
{
    _TLS_group = device;
    _TLS_group_size = size;
}

static void
set_default_cpu_group(int device, int size)
{
    _default_group = device;
    _default_group_size = size;
}

// Number of threads of a CPU group, or 0 if regions for it run on the host
static int
query_cpu_group_size(int device)
{
    int size = 0;
    #pragma omp target device(device) map(from: size)
    size = omp_is_initial_device() ? 0 : omp_get_max_threads();
    return size;
}

static int
in_parallel_region(void)
{
    return omp_get_level() > 0;
}

static int
get_num_devices(void)
{
    return omp_get_num_devices();
}

static const char *
get_device_uid(int device)
{
    return omp_get_uid_from_device(device);
}
#endif

static void
set_num_threads(int count)
{
    _TLS_num_threads = count;
}

static int
get_num_threads(void)
{
    if (_TLS_num_threads == 0)
    {
        // This is a thread that did not call launch_threads() but is still a
        // "main" thread, probably from e.g. threading.Thread() use, it still
        // has a TLS slot which is 0 from the lack of launch_threads() call
        _TLS_num_threads = _INIT_NUM_THREADS;
    }
#ifdef NUMBA_OMP_CPU_GROUPS
    int size = get_cpu_group_size();
    if (size > 0 && size < _TLS_num_threads)
        return size;
#endif
    return _TLS_num_threads;
}

static int
get_thread_id(void)
{
    return omp_get_thread_num();
}

static void
add_task(void *fn, void *args, void *dims, void *steps, void *data)
{
    puts("Running add_task() with omppool sequentially");
    typedef void (*func_ptr_t)(void *args, void *dims, void *steps, void *data);
    func_ptr_t func = reinterpret_cast<func_ptr_t>(fn);
    func(args, dims, steps, data);
}

typedef void (*gufunc_ptr_t)(char **args, size_t *dims, size_t *steps, void *data);

// Prepare the state of a thread that takes part in a parallel region
static void
init_worker(int num_threads)
{
#ifdef NUMBA_OMP_CPU_GROUPS
    // Nested regions stay on the CPUs of the team.
    set_cpu_group(_HOST, 0);
#endif
    set_num_threads(num_threads);
}

#ifdef NUMBA_OMP_CPU_GROUPS
#pragma omp begin declare target
#endif
// A CPU group runs a copy of this function from its device image. That image
// has its own thread-local variables, so init_thread points to the host's code.
static void
run_parallel_region(gufunc_ptr_t func, char **args, size_t *dimensions,
                    size_t *steps, void *data, size_t arg_len,
                    size_t array_count, int num_threads,
                    void (*init_thread)(int))
{
    // index variable in OpenMP 'for' statement must have signed integral type for MSVC
    const ptrdiff_t size = (ptrdiff_t)dimensions[0];

    // holds the shared variable for `num_threads`, this is a bit superfluous
    // but present to force thinking about the scope of validity
    int agreed_nthreads = num_threads;

    // Set the thread mask on the pragma such that the state is scope limited
    // and passed via a register on the OMP region call site, this limiting
    // global state and racing
    #pragma omp parallel num_threads(num_threads), shared(agreed_nthreads)
    {
        size_t * count_space = (size_t *)alloca(sizeof(size_t) * arg_len);
        char ** array_arg_space = (char**)alloca(sizeof(char*) * array_count);

        // tell the active thread team about the number of threads
        init_thread(agreed_nthreads);

        #pragma omp for
        for(ptrdiff_t r = 0; r < size; r++)
        {
            memcpy(count_space, dimensions, arg_len * sizeof(size_t));
            count_space[0] = 1;

            if(_DEBUG)
            {
                printf("THREAD %p:", count_space);
                printf("count_space: ");
                for(size_t j = 0; j < arg_len; j++)
                    printf("%zd, ", count_space[j]);
                printf("\n");
            }
            for(size_t j = 0; j < array_count; j++)
            {
                char * base = args[j];
                size_t step = steps[j];
                ptrdiff_t offset = step * r;
                array_arg_space[j] = base + offset;

                if(0&&_DEBUG)
                {
                    printf("Index %zu\n", j);
                    printf("-->Got base %p\n", (void *)base);
                    printf("-->Got step %zu\n", step);
                    printf("-->Got offset %td\n", offset);
                    printf("-->Got addr %p\n", (void *)array_arg_space[j]);
                }
            }

            if(_DEBUG)
            {
                printf("array_arg_space: ");
                for(size_t j = 0; j < array_count; j++)
                    printf("%p, ", (void *)array_arg_space[j]);
                printf("\n");
            }
            func(array_arg_space, count_space, steps, data);
        }
    }
}
#ifdef NUMBA_OMP_CPU_GROUPS
#pragma omp end declare target
#endif

static void
parallel_for(void *fn, char **args, size_t *dimensions, size_t *steps, void *data,
             size_t inner_ndim, size_t array_count, int num_threads)
{
    gufunc_ptr_t func = reinterpret_cast<gufunc_ptr_t>(fn);
    static bool printed = false;
    if(!printed && _DEBUG)
    {
        puts("Using parallel_for");
        printed = true;
    }

#if defined(_NOT_FORKSAFE)
    // Handle GNU OpenMP not being forksafe...
    // This checks if the pid set by the process that initialized this library
    // matches the parent of this pid. If they do match this is a fork() from
    // Python and not a spawn(), as spawn()s reinit the library. Forks are
    // dangerous as GNU OpenMP is not forksafe, so warn then terminate.
    if(_DEBUG_FORK)
    {
        printf("Registered parent pid=%d, my pid=%d, my parent pid=%d\n", parent_pid, getpid(), getppid());
    }
    if (parent_pid == getppid())
    {
        fprintf(stderr, "%s", "Terminating: fork() called from a process "
                "already using GNU OpenMP, this is unsafe.\n");
        raise(SIGTERM);
        return;
    }
#endif

    //     args = <ir.Argument '.1' of type i8**>,
    //     dimensions = <ir.Argument '.2' of type i64*>
    //     steps = <ir.Argument '.3' of type i64*>
    //     data = <ir.Argument '.4' of type i8*>

    const size_t arg_len = (inner_ndim + 1);
    if(_DEBUG)
    {
        printf("inner_ndim: %zu\n",inner_ndim);
        printf("arg_len: %zu\n", arg_len);
        printf("total: %zu\n", dimensions[0]);
        printf("dimensions: ");
        for(size_t j = 0; j < arg_len; j++)
            printf("%zu, ", ((size_t *)dimensions)[j]);
        printf("\nsteps: ");
        for(size_t j = 0; j < array_count; j++)
            printf("%zu, ", steps[j]);
        printf("\n*args: ");
        for(size_t j = 0; j < array_count; j++)
            printf("%p, ", (void *)args[j]);
        printf("\n");
    }

#ifdef NUMBA_OMP_CPU_GROUPS
    const int device = get_cpu_group();
    if (device != _HOST)
    {
        // The group shares the address space of the host.
        void (*init_thread)(int) = init_worker;
        #pragma omp target device(device) \
            firstprivate(func, init_thread, arg_len, array_count, num_threads) \
            is_device_ptr(args, dimensions, steps, data)
        {
            // Every target region starts with the default settings of the
            // device, launch_threads() only enables nesting on the host.
            omp_set_max_active_levels(omp_get_supported_active_levels());
            run_parallel_region(func, args, dimensions, steps, data, arg_len,
                                array_count, num_threads, init_thread);
        }
        return;
    }
#endif
    run_parallel_region(func, args, dimensions, steps, data, arg_len,
                        array_count, num_threads, init_worker);
}

// Look up `name` in any library already loaded into this process. Returns
// NULL if the symbol is not present, or if the symbol's value is NULL (the
// distinction is moot here, as the callers will not invoke a NULL fn).
// The `omp_` prefix is reserved by the OpenMP standard, so collisions with
// non-OpenMP libraries are not a concern; in mixed-runtime environments
// (e.g. libgomp + libiomp5 both loaded) this is best-effort and may resolve
// into a runtime other than the one Numba dynamically links against.
static void *find_loaded_symbol(const char *name)
{
#ifdef _WIN32
    HMODULE stack_modules[1024];
    HMODULE *modules = stack_modules;
    HMODULE *heap_modules = NULL;
    DWORD buf_size = sizeof(stack_modules);
    DWORD bytes_needed = 0;
    void *result = NULL;

    if(!EnumProcessModules(GetCurrentProcess(), modules, buf_size,
                           &bytes_needed))
        return NULL;

    // EnumProcessModules sets bytes_needed to the total bytes required. If
    // that exceeds our buffer the module list was truncated, so grow the
    // buffer to the queried size and re-enumerate to avoid skipping a
    // module. See the "increase the size of the array and call
    // EnumProcessModules again" guidance in the Remarks at
    // https://learn.microsoft.com/en-us/windows/win32/api/psapi/nf-psapi-enumprocessmodules
    if(bytes_needed > buf_size)
    {
        heap_modules = (HMODULE *)malloc(bytes_needed);
        if(heap_modules == NULL)
            return NULL;
        modules = heap_modules;
        buf_size = bytes_needed;
        if(!EnumProcessModules(GetCurrentProcess(), modules, buf_size,
                               &bytes_needed))
        {
            free(heap_modules);
            return NULL;
        }
    }

    // Clamp in case more modules loaded between the two calls (TOCTOU).
    DWORD count = bytes_needed / sizeof(HMODULE);
    if(count > buf_size / sizeof(HMODULE))
        count = buf_size / sizeof(HMODULE);
    for(DWORD i = 0; i < count; ++i)
    {
        FARPROC sym = GetProcAddress(modules[i], name);
        if(sym != NULL) {
            result = (void *)sym;
            break;
        }
    }
    free(heap_modules); // free(NULL) is a no-op
    return result;
#else
    // POSIX dlsym idiom: clear any prior error, look up, then check
    // dlerror() to distinguish "not present" from "found and is NULL".
    (void)dlerror();
    void *sym = dlsym(RTLD_DEFAULT, name);
    if(dlerror() != NULL)
        return NULL;
    return sym;
#endif
}

static void launch_threads(int count)
{
    // this must be called in a fork+thread safe region from Python
    static bool initialized = false;
#ifdef _NOT_FORKSAFE
    parent_pid = getpid(); // record the parent PID for use later
    if(_DEBUG_FORK)
    {
        printf("Setting parent as %d\n", parent_pid);
    }
#endif
    if(initialized)
        return;
    if(_DEBUG)
        puts("Using OpenMP");
    if(count < 1)
        return;
    omp_set_num_threads(count);

    // The OpenMP runtime is dynamically linked; the build-time _OPENMP
    // version does not predict which symbols exist in the loaded library.
    // Probe omp_set_max_active_levels (OpenMP 5.0+) at runtime and fall
    // back to the deprecated omp_set_nested if it isn't present.
    // Assign via a void** alias to avoid the implementation-defined
    // void*-to-function-pointer conversion that POSIX permits for dlsym.
    typedef void (*set_max_active_levels_fn)(int);
    typedef int  (*get_supported_active_levels_fn)(void);
    set_max_active_levels_fn set_max_levels = NULL;
    get_supported_active_levels_fn get_supported_levels = NULL;

    *(void **)(&set_max_levels)
        = find_loaded_symbol("omp_set_max_active_levels");
    if(set_max_levels != NULL)
    {
        *(void **)(&get_supported_levels)
            = find_loaded_symbol("omp_get_supported_active_levels");
        set_max_levels((get_supported_levels != NULL)
                       ? get_supported_levels() : 32);
    }
    else
    {
        omp_set_nested(0x1);
    }

    _INIT_NUM_THREADS = count;
}

static void synchronize(void)
{
}

static void ready(void)
{
}

MOD_INIT(omppool)
{
    PyObject *m;
    MOD_DEF(m, "omppool", "No docs", NULL)
    if (m == NULL)
        return MOD_ERROR_VAL;

    SetAttrStringFromVoidPointer(m, launch_threads);
    SetAttrStringFromVoidPointer(m, synchronize);
    SetAttrStringFromVoidPointer(m, ready);
    SetAttrStringFromVoidPointer(m, add_task);
    SetAttrStringFromVoidPointer(m, parallel_for);
    SetAttrStringFromVoidPointer(m, do_scheduling_signed);
    SetAttrStringFromVoidPointer(m, do_scheduling_unsigned);
    SetAttrStringFromVoidPointer(m, set_num_threads);
    SetAttrStringFromVoidPointer(m, get_num_threads);
    SetAttrStringFromVoidPointer(m, get_thread_id);
    SetAttrStringFromVoidPointer(m, set_parallel_chunksize);
    SetAttrStringFromVoidPointer(m, get_parallel_chunksize);
    SetAttrStringFromVoidPointer(m, get_sched_size);
    SetAttrStringFromVoidPointer(m, allocate_sched);
    SetAttrStringFromVoidPointer(m, deallocate_sched);
#ifdef NUMBA_OMP_CPU_GROUPS
    SetAttrStringFromVoidPointer(m, get_cpu_group);
    SetAttrStringFromVoidPointer(m, set_cpu_group);
    SetAttrStringFromVoidPointer(m, set_default_cpu_group);
    SetAttrStringFromVoidPointer(m, query_cpu_group_size);
    SetAttrStringFromVoidPointer(m, in_parallel_region);
    SetAttrStringFromVoidPointer(m, get_num_devices);
    SetAttrStringFromVoidPointer(m, get_device_uid);
#endif

    PyObject *tmp = PyString_FromString(_OMP_VENDOR);
    PyObject_SetAttrString(m, "openmp_vendor", tmp);
    Py_DECREF(tmp);

    return MOD_SUCCESS_VAL(m);
}
