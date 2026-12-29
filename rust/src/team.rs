//! Threads that share the work of a step.
//!
//! Work comes in tasks, numbered from 0 on, that every thread takes in this order as soon as it is ready. What a task
//! computes must not depend on the thread that does it: then the result is the same for any number of threads.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex};

type Work<'a> = dyn Fn(usize, usize) + Sync + 'a;

/// In `state`: the work is open to threads that have not begun with it. Below, the number of helpers that are at it;
/// above, a number that changes with every work.
const OPEN: u64 = 1 << 31;
const NEXT: u64 = 1 << 32;

/// How often a helper looks for new work before it goes to sleep: some 20 microseconds, about as long as waking takes.
const LOOKS: usize = 1000;

/// The thread that owns the team, and helpers that live as long as `Team::with` runs.
pub struct Team {
    size: usize,
    state: AtomicU64,
    task: AtomicUsize, // the next one
    work: UnsafeCell<Option<(&'static Work<'static>, usize)>>,
    over: AtomicBool,
    broken: AtomicBool, // a helper has panicked
    asleep: AtomicUsize,
    bed: Mutex<()>,
    bell: Condvar,
}

// `work` is written only while no helper is at it, see `each`
unsafe impl Sync for Team {}

/// Runs when it goes out of scope, also in a panic.
struct Finally<F: FnMut()>(F);

impl<F: FnMut()> Drop for Finally<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

impl Team {
    /// Without helpers.
    pub fn alone() -> Self {
        Team {
            size: 1, state: AtomicU64::new(0), task: AtomicUsize::new(0), work: UnsafeCell::new(None), over: AtomicBool::new(false),
            broken: AtomicBool::new(false), asleep: AtomicUsize::new(0), bed: Mutex::new(()), bell: Condvar::new(),
        }
    }

    /// Calls `f` with a team of up to `size` threads, this one included; fewer if the system has no more.
    pub fn with<R>(size: usize, f: impl FnOnce(&Team) -> R) -> R {
        let mut team = Team::alone();
        if size < 2 || cfg!(target_family = "wasm") {
            return f(&team);
        }
        team.size = size;
        let team = &team;
        std::thread::scope(|scope| {
            for helper in 1..size {
                if std::thread::Builder::new().name("biolgca".into()).spawn_scoped(scope, move || team.help(helper)).is_err() {
                    break;
                }
            }
            let _end = Finally(|| {
                team.over.store(true, SeqCst);
                team.ring();
            });
            f(team)
        })
    }

    /// How many threads there may be: the first argument of the work is below this.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Calls `work(thread, task)` for every task below `tasks`, and returns when all are done.
    pub fn each(&self, tasks: usize, work: &Work) {
        if cfg!(target_family = "wasm") || self.size < 2 || tasks < 2 {
            (0..tasks).for_each(|task| work(0, task));
            return;
        }
        // the state is closed and nobody is at work, so that nobody reads what changes here
        self.task.store(0, Relaxed);
        unsafe { *self.work.get() = Some((std::mem::transmute::<&Work, &'static Work<'static>>(work), tasks)) };
        let number = self.state.load(Relaxed) & !(NEXT - 1);
        self.state.store(number.wrapping_add(NEXT) | OPEN, SeqCst);
        if self.asleep.load(SeqCst) > 0 {
            self.ring();
        }
        {
            // `work` may not go away before the helpers have left it, whatever happens here
            let _end = Finally(|| {
                self.state.fetch_and(!OPEN, SeqCst);
                let mut looks = 0;
                while self.state.load(Acquire) & (OPEN - 1) != 0 {
                    looks += 1;
                    if looks < LOOKS { std::hint::spin_loop() } else { std::thread::yield_now() }
                }
            });
            self.take(0, work, tasks);
        }
        assert!(!self.broken.load(SeqCst), "a thread of the core has failed");
    }

    #[inline(always)]
    fn take(&self, thread: usize, work: &Work, tasks: usize) {
        loop {
            let task = self.task.fetch_add(1, Relaxed);
            if task >= tasks {
                return;
            }
            work(thread, task);
        }
    }

    fn ring(&self) {
        drop(self.bed.lock());
        self.bell.notify_all();
    }

    /// What a helper does until the end.
    fn help(&self, thread: usize) {
        let (mut done, mut looks) = (0, 0); // the number of the last work
        while !self.over.load(SeqCst) {
            let state = self.state.load(SeqCst);
            if state & OPEN == 0 || state / NEXT == done {
                looks += 1;
                if looks < LOOKS {
                    std::hint::spin_loop();
                    continue;
                }
                let bed = self.bed.lock().unwrap();
                self.asleep.fetch_add(1, SeqCst);
                let nothing = |_: &mut ()| {
                    let state = self.state.load(SeqCst);
                    !self.over.load(SeqCst) && (state & OPEN == 0 || state / NEXT == done)
                };
                drop(self.bell.wait_while(bed, nothing).unwrap());
                self.asleep.fetch_sub(1, SeqCst);
                looks = 0;
                continue;
            }
            // only works that are still open: the owner does not wait for helpers that come too late
            if self.state.compare_exchange(state, state + 1, SeqCst, SeqCst).is_err() {
                continue;
            }
            (done, looks) = (state / NEXT, 0);
            let _end = Finally(|| {
                if std::thread::panicking() {
                    self.broken.store(true, SeqCst);
                }
                self.state.fetch_sub(1, SeqCst);
            });
            let (work, tasks) = unsafe { (*self.work.get()).unwrap() };
            self.take(thread, work, tasks);
        }
    }
}

/// An array of which every task reads and writes a part of its own.
pub struct Parts<T>(*mut T, usize);

impl<T> Clone for Parts<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Parts<T> {}
unsafe impl<T: Send> Send for Parts<T> {}
unsafe impl<T: Send> Sync for Parts<T> {}

impl<T> Parts<T> {
    pub fn of(values: &mut [T]) -> Self {
        Parts(values.as_mut_ptr(), values.len())
    }

    pub fn len(&self) -> usize {
        self.1
    }

    /// # Safety
    /// The array is still there, and nobody writes to this part as long as the result is in use.
    #[inline(always)]
    pub unsafe fn read<'a>(&self, from: usize, len: usize) -> &'a [T] {
        assert!(from <= self.1 && len <= self.1 - from);
        unsafe { std::slice::from_raw_parts(self.0.add(from), len) }
    }

    /// # Safety
    /// The array is still there, and nobody else uses this part as long as the result is in use.
    #[inline(always)]
    pub unsafe fn write<'a>(&self, from: usize, len: usize) -> &'a mut [T] {
        assert!(from <= self.1 && len <= self.1 - from);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(from), len) }
    }

    /// # Safety
    /// As `write`.
    #[inline(always)]
    pub unsafe fn set(&self, at: usize, value: T) {
        unsafe { self.write(at, 1)[0] = value }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_is_done_once() {
        for size in [1, 2, 3, 8] {
            Team::with(size, |team| {
                let mut counts = vec![0u32; 1000];
                for round in 0..2000 {
                    let tasks = round % 40;
                    let parts = Parts::of(&mut counts);
                    team.each(tasks, &|thread, task| {
                        assert!(thread < size);
                        unsafe { parts.write(task, 1)[0] += 1 };
                    });
                    if round % 500 == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(2)); // the helpers fall asleep
                    }
                }
                for (task, &count) in counts.iter().enumerate() {
                    assert_eq!(count as usize, (0..2000).filter(|round| round % 40 > task).count());
                }
            });
        }
    }

    #[test]
    fn a_panic_reaches_the_caller() {
        for bad in [0, 63] {
            let run = || Team::with(4, |team| team.each(64, &|_, task| assert!(task != bad, "this task fails")));
            assert!(std::panic::catch_unwind(run).is_err());
        }
    }
}
