use std::{
    fmt,
    hash::{Hash, Hasher},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Clone)]
pub(crate) struct Handle(Arc<AtomicUsize>);

impl PartialEq for Handle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for Handle {}

impl Hash for Handle {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::ptr::hash(Arc::as_ptr(&self.0), state);
    }
}

impl fmt::Debug for Handle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Pointer::fmt(&Arc::as_ptr(&self.0), f)
    }
}

pub(crate) struct Store<T>(Vec<(Handle, T)>);

impl<T> Default for Store<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> Store<T> {
    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn insert_with(&mut self, make: impl FnOnce(&Handle) -> T) -> Handle {
        let id = Handle(Arc::new(AtomicUsize::new(self.len())));
        let entry = make(&id);
        self.0.push((id.clone(), entry));
        id
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter().map(|(_, entry)| entry)
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        self.0.iter_mut().map(|(_, entry)| entry)
    }

    fn index(&self, id: &Handle) -> Option<usize> {
        // Only an exclusive borrow can move entries. Check identity for foreign or stale handles.
        let index = id.0.load(Ordering::Relaxed);
        let (current, _) = self.0.get(index)?;
        (current == id).then_some(index)
    }

    pub(crate) fn get(&self, id: &Handle) -> Option<&T> {
        Some(&self.0[self.index(id)?].1)
    }

    pub(crate) fn get_mut(&mut self, id: &Handle) -> Option<&mut T> {
        let index = self.index(id)?;
        Some(&mut self.0[index].1)
    }

    pub(crate) fn remove(&mut self, id: &Handle) -> Option<T> {
        let index = self.index(id)?;
        let (_, entry) = self.0.swap_remove(index);
        if let Some((moved, _)) = self.0.get(index) {
            moved.0.store(index, Ordering::Relaxed);
        }
        Some(entry)
    }
}
