//! Runs Jolt's jobs on threads that the application owns.

use crate::{
    callbacks::{Panics, lock},
    sys::*,
};
use std::{
    collections::VecDeque,
    ffi::{c_char, c_void},
    fmt,
    sync::{Arc, Mutex, Weak},
};

type Task = Box<dyn FnOnce() + Send>;

/// The threads that help the calling thread with a step.
///
/// Results don't depend on which thread runs a task, as long as the threads use the same
/// floating-point mode.
#[derive(Debug, Clone, Default)]
pub enum Workers {
    /// The calling thread runs the whole step.
    #[default]
    None,
    /// This many threads, which Jolt starts for the world. They sleep between steps.
    Threads(u16),
    /// The threads of a pool that you own.
    Pool {
        /// Hands tasks to the pool.
        spawner: Spawner,
        /// The most tasks that the world has in the pool at a time.
        max_tasks: u16,
    },
}

impl Workers {
    pub(crate) fn count(&self) -> u16 {
        match *self {
            Self::None => 0,
            Self::Threads(count) => count,
            Self::Pool { max_tasks, .. } => max_tasks,
        }
    }
}

/// Hands tasks to a thread pool of your own, so that a world doesn't start any threads.
///
/// ```
/// let spawner = jolt::Spawner::new(|task| {
///     std::thread::spawn(task);
/// });
/// let world = jolt::World::with_settings(jolt::WorldSettings {
///     workers: jolt::Workers::Pool {
///         spawner,
///         max_tasks: 2,
///     },
///     ..Default::default()
/// })?;
/// # Ok::<(), jolt::Error>(())
/// ```
#[derive(Clone)]
pub struct Spawner(Arc<dyn Fn(Task) + Send + Sync>);

impl Spawner {
    /// The function should queue the task and return. A step doesn't wait for tasks that haven't
    /// started, and runs their work itself, so the pool can run them late or drop them.
    ///
    /// Each step starts many short tasks. Any thread of a step can call the function. If it panics,
    /// the panic resumes at the end of the step.
    pub fn new(spawn: impl Fn(Box<dyn FnOnce() + Send>) + Send + Sync + 'static) -> Self {
        Self(Arc::new(spawn))
    }
}

impl fmt::Debug for Spawner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Spawner").finish_non_exhaustive()
    }
}

/// The job system of a world.
pub(crate) enum Jobs {
    /// Runs on the calling thread, or on threads that Jolt starts.
    Native(Owned<JobSystem>),
    Lent(Arc<LentJobs>),
}

impl Jobs {
    /// The caller must have registered Jolt's allocator.
    pub(crate) unsafe fn new(workers: Workers, panics: &Arc<Panics>) -> Self {
        // SAFETY: The caller registered Jolt's allocator.
        unsafe {
            let max_jobs = JPH_cMaxPhysicsJobs() as u32;
            match workers {
                Workers::Pool { spawner, max_tasks } => Self::Lent(LentJobs::new(
                    usize::from(max_tasks),
                    spawner,
                    Arc::clone(panics),
                )),
                Workers::None | Workers::Threads(0) => {
                    Self::Native(JobSystemSingleThreaded_new_u32(max_jobs).upcast())
                }
                Workers::Threads(count) => Self::Native(
                    JobSystemThreadPool_new_u32_u32_i32(
                        max_jobs,
                        JPH_cMaxPhysicsBarriers() as u32,
                        i32::from(count),
                    )
                    .upcast::<JobSystemWithBarrier>()
                    .upcast(),
                ),
            }
        }
    }

    pub(crate) fn as_ptr(&self) -> *mut JobSystem {
        match self {
            Self::Native(jobs) => jobs.as_ptr(),
            Self::Lent(jobs) => jobs.as_ptr(),
        }
    }

    /// Lets go of jobs that finished before a task got to them. Call this after a step.
    pub(crate) fn finish(&self) {
        if let Self::Lent(jobs) = self {
            jobs.run_all();
        }
    }
}

/// A job system whose queue is emptied by tasks. Jolt's barriers run any jobs that no task has
/// started on the thread that waits for them. Its callbacks refer to this object, which only the
/// world owns. Otherwise a task could drop the spawner, and with it the pool that runs the task.
pub(crate) struct LentJobs {
    shared: Arc<Shared>,
    max_tasks: usize,
    spawner: Spawner,
    panics: Arc<Panics>,
}

/// What tasks use. They can outlive the world.
struct Shared {
    queue: Mutex<Queue>,
    // Releasing a job calls this.
    native: Owned<JobSystemWithBarrier>,
}

#[derive(Default)]
struct Queue {
    /// Each holds a reference.
    jobs: VecDeque<*mut JobSystem_Job>,
    /// Tasks that were spawned and haven't seen an empty queue yet.
    tasks: usize,
}

// SAFETY: Jolt's jobs count their references atomically and are made to run on any thread. The
// native system has no state of its own except for barriers, which are atomic as well.
unsafe impl Send for Shared {}
// SAFETY: As above.
unsafe impl Sync for Shared {}

impl LentJobs {
    /// The caller must have registered Jolt's allocator.
    unsafe fn new(max_tasks: usize, spawner: Spawner, panics: Arc<Panics>) -> Arc<Self> {
        Arc::new_cyclic(|jobs: &Weak<Self>| {
            // SAFETY: Creating the system calls none of the callbacks. During a step the object is
            // live, and later the only callback is `free_job`, which doesn't use it.
            let native = unsafe {
                let native = JobSystemWithBarrier_from_callbacks(
                    jobs.as_ptr().cast_mut().cast(),
                    &JobSystemWithBarrierCallbacks {
                        GetMaxConcurrency: max_concurrency,
                        CreateJob: create_job,
                        CreateJobs: create_jobs,
                        CreateBarrier: None,
                        DestroyBarrier: None,
                        WaitForJobs: None,
                        QueueJob: queue_job,
                        QueueJobs: queue_jobs,
                        FreeJob: free_job,
                    },
                );
                JobSystemWithBarrier_Init(native.as_ptr(), JPH_cMaxPhysicsBarriers() as u32);
                native
            };
            Self {
                shared: Arc::new(Shared {
                    queue: Mutex::default(),
                    native,
                }),
                max_tasks,
                spawner,
                panics,
            }
        })
    }

    fn as_ptr(&self) -> *mut JobSystem {
        // SAFETY: The native system is live.
        unsafe { JobSystemWithBarrier_as_JobSystem(self.shared.native.as_ptr()) }
    }

    /// Queues jobs, and spawns a task for each if there is room.
    unsafe fn push(&self, jobs: &[*mut JobSystem_Job]) {
        let spawned = {
            let mut queue = lock(&self.shared.queue);
            for &job in jobs {
                // SAFETY: The caller supplies live jobs. The queue takes this reference.
                unsafe { JobSystem_Job_AddRef(job, 1) }
                queue.jobs.push_back(job);
            }
            let spawned = queue.jobs.len().min(self.max_tasks - queue.tasks);
            queue.tasks += spawned;
            spawned
        };
        for _ in 0..spawned {
            let worker = Worker {
                shared: Arc::clone(&self.shared),
                counted: true,
            };
            self.panics
                .catch(|| (self.spawner.0)(Box::new(move || worker.run())));
        }
    }

    /// Leaves the queue empty until the next step, so dropping this object has nothing to release.
    fn run_all(&self) {
        let next = || lock(&self.shared.queue).jobs.pop_front();
        while let Some(job) = next() {
            // SAFETY: The job came from the queue.
            unsafe { run(job) }
        }
    }
}

/// Runs a job that the queue held, and releases its reference. Jolt runs each job only once.
unsafe fn run(job: *mut JobSystem_Job) {
    // SAFETY: The caller passes on the reference.
    unsafe {
        JobSystem_Job_Execute(job);
        JobSystem_Job_Release(job);
    }
}

/// A task that runs jobs until the queue is empty.
struct Worker {
    shared: Arc<Shared>,
    /// Whether the queue still counts this task. It stops as the task finds no more jobs, or if the
    /// pool drops the task.
    counted: bool,
}

impl Worker {
    fn run(mut self) {
        loop {
            let mut queue = lock(&self.shared.queue);
            let Some(job) = queue.jobs.pop_front() else {
                queue.tasks -= 1;
                drop(queue);
                self.counted = false;
                return;
            };
            drop(queue);
            // SAFETY: The job came from the queue.
            unsafe { run(job) }
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if self.counted {
            lock(&self.shared.queue).tasks -= 1;
        }
    }
}

// Jolt passes on the pointer registered by `new`. The world keeps the object alive for as long as Jolt
// creates or queues jobs.

unsafe extern "C" fn max_concurrency(data: *mut c_void) -> i32 {
    // SAFETY: As above.
    let jobs = unsafe { &*data.cast::<LentJobs>() };
    // The settings limit this to a small number. The stepping thread also counts.
    jobs.max_tasks as i32 + 1
}

unsafe extern "C" fn create_job(
    data: *mut c_void,
    name: *const c_char,
    color: *const Color,
    function: *const std_function_void,
    dependencies: u32,
    result: *mut JobSystem_JobHandle,
) {
    // SAFETY: Jolt passes live arguments, and an empty handle for the result.
    unsafe { create_jobs(data, name, color, function, result, 1, dependencies) }
}

/// Creates jobs, and queues them unless they wait for others.
unsafe extern "C" fn create_jobs(
    data: *mut c_void,
    name: *const c_char,
    color: *const Color,
    function: *const std_function_void,
    results: *mut JobSystem_JobHandle,
    count: u32,
    dependencies: u32,
) {
    // SAFETY: Jolt passes live arguments, which the jobs copy, and an array of `count` handles for
    // the results. The handles keep the jobs alive.
    unsafe {
        let jobs = &*data.cast::<LentJobs>();
        let created: Vec<_> = (0..count as usize)
            .map(|i| {
                let job = JobSystem_Job_new(name, color, jobs.as_ptr(), function, dependencies);
                let handle = JobSystem_JobHandle_new_JobSystem_Job(job.as_ptr());
                let result = JobSystem_JobHandle_at(results, i).cast_mut();
                JobSystem_JobHandle_assign_JobSystem_JobHandle(result, handle.as_ptr());
                job.as_ptr()
            })
            .collect();
        if dependencies == 0 {
            jobs.push(&created);
        }
    }
}

unsafe extern "C" fn queue_job(data: *mut c_void, job: *mut JobSystem_Job) {
    // SAFETY: Jolt passes a live job.
    unsafe { (*data.cast::<LentJobs>()).push(&[job]) }
}

unsafe extern "C" fn queue_jobs(data: *mut c_void, jobs: *mut *mut JobSystem_Job, count: u32) {
    // SAFETY: Jolt passes an array of `count` live jobs.
    unsafe {
        let jobs = std::slice::from_raw_parts(jobs, count as usize);
        (*data.cast::<LentJobs>()).push(jobs);
    }
}

unsafe extern "C" fn free_job(_: *mut c_void, job: *mut JobSystem_Job) {
    // SAFETY: Jolt released the last reference to the job.
    unsafe { JobSystem_Job_free(job) }
}
