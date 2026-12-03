use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

pub(super) const NAVIGATION_TIMEOUT: Duration = Duration::from_secs(40);
pub(super) const POLL_INTERVAL: Duration = Duration::from_millis(10);

#[derive(Clone, Default)]
pub(super) struct WindowLifetime(Arc<AtomicBool>);

impl WindowLifetime {
    pub fn close(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub fn closed(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Clone, Default)]
pub(super) struct Generation(Arc<AtomicU64>);

impl Generation {
    pub fn current(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub fn revoke(&self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }

    pub fn begin(&self, observed: u64) -> Option<u64> {
        let next = observed.checked_add(1)?;
        self.0
            .compare_exchange(observed, next, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| next)
    }
}

#[derive(Clone)]
pub(super) struct Deadline {
    end: Instant,
    lifetime: WindowLifetime,
    generation: Option<(Generation, u64)>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Stop {
    Cancelled,
    Deadline,
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Cancelled => "Browser action cancelled",
            Self::Deadline => "Browser action deadline expired",
        })
    }
}

impl Deadline {
    pub fn new(duration: Duration, lifetime: WindowLifetime) -> Self {
        Self {
            end: Instant::now() + duration,
            lifetime,
            generation: None,
        }
    }

    pub fn navigate(lifetime: WindowLifetime) -> Self {
        Self::new(NAVIGATION_TIMEOUT, lifetime)
    }

    pub fn bind(mut self, generation: Generation, id: u64) -> Self {
        self.generation = Some((generation, id));
        self
    }

    pub fn remaining(&self) -> Result<Duration, Stop> {
        if self.lifetime.closed()
            || self
                .generation
                .as_ref()
                .is_some_and(|(generation, id)| generation.current() != *id)
        {
            return Err(Stop::Cancelled);
        }
        self.end
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or(Stop::Deadline)
    }

    pub fn check(&self) -> Result<(), Stop> {
        self.remaining().map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn back_revokes_running_and_queued_navigation() {
        let life = WindowLifetime::default();
        let fence = Generation::default();
        let old = fence.current();
        let first = fence.begin(old).unwrap();
        let scope = Deadline::navigate(life.clone()).bind(fence.clone(), first);
        assert!(scope.check().is_ok());

        fence.revoke();
        assert_eq!(scope.check(), Err(Stop::Cancelled));
        assert!(fence.begin(old).is_none());
        assert!(fence.begin(first).is_none());
        let second = fence.begin(fence.current()).unwrap();
        let scope = Deadline::navigate(life.clone()).bind(fence, second);
        assert!(scope.check().is_ok());
        life.close();
        assert_eq!(scope.check(), Err(Stop::Cancelled));
    }

    #[test]
    fn render_inherits_the_action_deadline() {
        let end = Instant::now();
        let network = Deadline {
            end,
            lifetime: WindowLifetime::default(),
            generation: None,
        };
        let render = network.clone();
        assert_eq!(render.end, end);
        assert_eq!(render.check(), Err(Stop::Deadline));
    }
}
