pub use crate::abi::MAX_LABEL_BYTES;
use crate::abi::{DENIED, EXISTS, FULL, INVALID, NOT_EMPTY, NOT_FOUND, TOO_LARGE};
use crate::atlas::Layout;

pub const MAX_NODES: usize = 128;
pub const MAX_BLOB_BYTES: usize = 4096;

const ROOT: u32 = 0;
const ROOT_LABEL: &[u8] = b"\xe6\xa0\xb9";
const ROOT_PATH: &[u8] = b"@\xe6\xa0\xb9";
const MAX_READERS: usize = 16;
const TICKETS: usize = 256;
const SIGN_BASE: u32 = 0x6700;
const FIRST_SIGN_OFFSET: u32 = 0x28; // 木
const TICKET_MASK: u32 = TICKETS as u32 - 1;

// Zero is the unused serial and the empty edge. A live edge can only point at
// a non-root slot. The wire image consists solely of aligned integers and bytes.
#[repr(C)]
struct Node {
    serial: u32,
    parent: u32,
    ticket: u32,
    owner: u32,
    version: u32,
    cursor: u32,
    label_len: u32,
    data_len: u32,
    layout: Layout,
    readers: [u32; MAX_READERS],
    children: [u32; TICKETS],
    label: [u8; MAX_LABEL_BYTES],
    data: [u8; MAX_BLOB_BYTES],
}

#[repr(C)]
pub struct Fs {
    seed: [u32; 4],
    next_serial: u32,
    nodes: [Node; MAX_NODES],
}

const _: () = {
    assert!(core::mem::align_of::<Layout>() == core::mem::align_of::<u32>());
    assert!(
        core::mem::size_of::<Node>()
            == (8 + MAX_READERS + TICKETS) * 4
                + core::mem::size_of::<Layout>()
                + MAX_LABEL_BYTES
                + MAX_BLOB_BYTES
    );
    assert!(core::mem::size_of::<Fs>() == 5 * 4 + MAX_NODES * core::mem::size_of::<Node>());
};

impl Fs {
    pub(crate) fn v2(&mut self, io: &mut impl crate::volume_v2::Fields) {
        const {
            assert!(
                MAX_NODES == crate::volume_v2::NODE_COUNT
                    && TICKETS == 256
                    && MAX_READERS == 16
                    && MAX_LABEL_BYTES == 64
                    && MAX_BLOB_BYTES == 4096
            )
        };
        io.words(&mut self.seed);
        io.word(&mut self.next_serial);
        for n in &mut self.nodes {
            io.word(&mut n.serial);
            io.word(&mut n.parent);
            io.word(&mut n.ticket);
            io.word(&mut n.owner);
            io.word(&mut n.version);
            io.word(&mut n.cursor);
            io.word(&mut n.label_len);
            io.word(&mut n.data_len);
            n.layout.v2(io);
            io.words(&mut n.readers);
            io.words(&mut n.children);
            io.bytes(&mut n.label);
            io.bytes(&mut n.data);
        }
    }
    pub fn init(&mut self, seed: [u32; 4]) {
        // Avoid constructing a filesystem-sized temporary on the device stack.
        // Every field accepts an all-zero representation.
        unsafe { core::ptr::write_bytes(self, 0, 1) };
        self.seed = seed;
        self.next_serial = 2;
        let root = &mut self.nodes[ROOT as usize];
        root.serial = 1;
        root.version = 1;
        root.label_len = ROOT_LABEL.len() as u32;
        root.layout = Layout::EMPTY;
        root.label[..ROOT_LABEL.len()].copy_from_slice(ROOT_LABEL);
    }

    fn node(&self, slot: u32) -> Result<&Node, u32> {
        self.nodes
            .get(slot as usize)
            .filter(|node| node.serial != 0)
            .ok_or(NOT_FOUND)
    }

    fn validate_label(label: &[u8]) -> Result<(), u32> {
        if label.len() > MAX_LABEL_BYTES {
            return Err(TOO_LARGE);
        }
        if label.is_empty() || core::str::from_utf8(label).is_err() {
            return Err(INVALID);
        }
        Ok(())
    }

    fn readable(node: &Node, who: u32) -> bool {
        who == 0 || node.serial == 1 || node.owner == who || node.readers.contains(&who)
    }

    fn check_read(&self, who: u32, mut slot: u32) -> Result<&Node, u32> {
        let original = self.node(slot)?;
        for _ in 0..MAX_NODES {
            let node = self.node(slot)?;
            if !Self::readable(node, who) {
                return Err(DENIED);
            }
            if slot == ROOT {
                return Ok(original);
            }
            slot = node.parent;
        }
        Err(INVALID)
    }

    fn check_write(&self, who: u32, slot: u32) -> Result<&Node, u32> {
        let node = self.check_read(who, slot)?;
        if slot == ROOT || (who != 0 && node.owner != who) {
            return Err(DENIED);
        }
        Ok(node)
    }

    pub fn can_write(&self, who: u32, slot: u32) -> Result<(), u32> {
        self.check_write(who, slot).map(|_| ())
    }

    fn match_label(&self, parent: &Node, label: &[u8]) -> Option<u32> {
        parent.children[..parent.cursor as usize]
            .iter()
            .copied()
            .find(|&slot| slot != 0 && self.label(slot) == Ok(label))
    }

    fn insert(
        &mut self,
        who: u32,
        parent: u32,
        label: &[u8],
        bytes: &[u8],
        reader: u32,
    ) -> Result<u32, u32> {
        Self::validate_label(label)?;
        if bytes.len() > MAX_BLOB_BYTES {
            return Err(TOO_LARGE);
        }
        let directory = self.check_read(who, parent)?;
        if parent != ROOT && who != 0 && directory.owner != who {
            return Err(DENIED);
        }
        if self.match_label(directory, label).is_some() {
            return Err(EXISTS);
        }
        let ticket = directory.cursor as usize;
        if ticket == TICKETS {
            return Err(crate::abi::ADDRESS_EXHAUSTED);
        }
        let slot = self
            .nodes
            .iter()
            .position(|node| node.serial == 0)
            .ok_or(crate::abi::NODE_SLOTS_FULL)?;
        let next_serial = self.next_serial.checked_add(1).ok_or(FULL)?;

        // All fallible operations precede publication of the edge.
        let node = &mut self.nodes[slot];
        node.serial = self.next_serial;
        node.parent = parent;
        node.ticket = ticket as u32;
        node.owner = who;
        node.version = 1;
        node.label_len = label.len() as u32;
        node.data_len = bytes.len() as u32;
        node.layout = Layout::linear(node.data_len);
        node.label[..label.len()].copy_from_slice(label);
        node.data[..bytes.len()].copy_from_slice(bytes);
        if reader != who {
            node.readers[0] = reader;
        }
        let directory = &mut self.nodes[parent as usize];
        directory.children[ticket] = slot as u32;
        directory.cursor += 1;
        self.next_serial = next_serial;
        Ok(slot as u32)
    }

    pub fn create(&mut self, who: u32, parent: u32, label: &[u8]) -> Result<u32, u32> {
        self.insert(who, parent, label, &[], 0)
    }

    pub fn publish(
        &mut self,
        who: u32,
        parent: u32,
        label: &[u8],
        bytes: &[u8],
        reader: u32,
    ) -> Result<u32, u32> {
        if reader == 0 {
            return Err(INVALID);
        }
        self.insert(who, parent, label, bytes, reader)
    }

    pub fn find(&self, who: u32, parent: u32, label: &[u8]) -> Result<u32, u32> {
        Self::validate_label(label)?;
        let directory = self.check_read(who, parent)?;
        let slot = self.match_label(directory, label).ok_or(NOT_FOUND)?;
        if !Self::readable(self.node(slot)?, who) {
            return Err(DENIED);
        }
        Ok(slot)
    }

    fn stencil_step(&self, parent: &Node) -> u32 {
        let seed = self.seed[(parent.serial & 3) as usize];
        seed.rotate_left(parent.serial & 31)
            .wrapping_add(parent.serial)
            | 1
    }

    fn sign(&self, parent: &Node, ticket: u32) -> u32 {
        SIGN_BASE
            + (FIRST_SIGN_OFFSET.wrapping_add(ticket.wrapping_mul(self.stencil_step(parent)))
                & TICKET_MASK)
    }

    fn ticket(&self, parent: &Node, sign: u32) -> u32 {
        let step = self.stencil_step(parent);
        // An odd value is its own inverse modulo 8. Two Newton steps give
        // enough bits for the inverse modulo 256, even after integer wrapping.
        let inverse = step.wrapping_mul(2u32.wrapping_sub(step.wrapping_mul(step)));
        let inverse = inverse.wrapping_mul(2u32.wrapping_sub(step.wrapping_mul(inverse)));
        sign.wrapping_sub(SIGN_BASE + FIRST_SIGN_OFFSET)
            .wrapping_mul(inverse)
            & TICKET_MASK
    }

    pub fn lookup(&self, who: u32, path: &[u8]) -> Result<u32, u32> {
        let tail = path.strip_prefix(ROOT_PATH).ok_or(INVALID)?;
        let signs = core::str::from_utf8(tail).map_err(|_| INVALID)?;
        if !signs
            .chars()
            .all(|sign| ('\u{4e00}'..='\u{9fff}').contains(&sign))
        {
            return Err(INVALID);
        }
        let mut slot = ROOT;
        let mut directory = self.node(ROOT)?;
        for sign in signs.chars().map(|sign| sign as u32) {
            if !(SIGN_BASE..SIGN_BASE + TICKETS as u32).contains(&sign) {
                return Err(NOT_FOUND);
            }
            let ticket = self.ticket(directory, sign) as usize;
            slot = directory.children[ticket];
            if slot == ROOT {
                return Err(NOT_FOUND);
            }
            directory = self.node(slot)?;
            if !Self::readable(directory, who) {
                return Err(DENIED);
            }
        }
        Ok(slot)
    }

    pub fn bind(&mut self, who: u32, slot: u32, bytes: &[u8]) -> Result<(), u32> {
        let len = u32::try_from(bytes.len()).map_err(|_| TOO_LARGE)?;
        self.bind_atlas(who, slot, Layout::linear(len), bytes)
    }

    pub fn bind_atlas(
        &mut self,
        who: u32,
        slot: u32,
        layout: Layout,
        bytes: &[u8],
    ) -> Result<(), u32> {
        self.prepare_atlas(who, slot, layout, bytes.len())?
            .copy_from_slice(bytes);
        Ok(())
    }

    pub fn prepare_atlas(
        &mut self,
        who: u32,
        slot: u32,
        layout: Layout,
        len: usize,
    ) -> Result<&mut [u8], u32> {
        if len > MAX_BLOB_BYTES {
            return Err(TOO_LARGE);
        }
        let node = self.check_write(who, slot)?;
        if !layout.valid(len) {
            return Err(INVALID);
        }
        let version = node.version.checked_add(1).ok_or(FULL)?;
        let old_len = node.data_len as usize;
        let node = &mut self.nodes[slot as usize];
        if len < old_len {
            node.data[len..old_len].fill(0);
        }
        node.data_len = len as u32;
        node.layout = layout;
        node.version = version;
        Ok(&mut node.data[..len])
    }

    pub fn read(&self, who: u32, slot: u32) -> Result<&[u8], u32> {
        self.atlas(who, slot).map(|(_, data)| data)
    }

    pub fn atlas(&self, who: u32, slot: u32) -> Result<(Layout, &[u8]), u32> {
        let node = self.check_read(who, slot)?;
        Ok((node.layout, &node.data[..node.data_len as usize]))
    }

    pub fn grant(&mut self, who: u32, slot: u32, reader: u32) -> Result<(), u32> {
        if reader == 0 {
            return Err(INVALID);
        }
        let node = self.check_write(who, slot)?;
        if reader == node.owner || node.readers.contains(&reader) {
            return Ok(());
        }
        let i = node
            .readers
            .iter()
            .position(|&current| current == 0)
            .ok_or(FULL)?;
        self.nodes[slot as usize].readers[i] = reader;
        Ok(())
    }

    pub fn rename(&mut self, who: u32, slot: u32, label: &[u8]) -> Result<(), u32> {
        Self::validate_label(label)?;
        let node = self.check_write(who, slot)?;
        let parent = self.node(node.parent)?;
        if let Some(other) = self.match_label(parent, label) {
            return if other == slot { Ok(()) } else { Err(EXISTS) };
        }
        let node = &mut self.nodes[slot as usize];
        node.label[..label.len()].copy_from_slice(label);
        node.label[label.len()..].fill(0);
        node.label_len = label.len() as u32;
        Ok(())
    }

    pub fn remove(&mut self, who: u32, slot: u32) -> Result<(), u32> {
        let node = self.check_write(who, slot)?;
        if node.children.iter().any(|&child| child != 0) {
            return Err(NOT_EMPTY);
        }
        let parent = node.parent as usize;
        let ticket = node.ticket as usize;
        self.nodes[parent].children[ticket] = 0;
        // Clearing the slot also removes all old grants and stale bytes.
        unsafe { core::ptr::write_bytes(&mut self.nodes[slot as usize], 0, 1) };
        Ok(())
    }

    pub fn path(&self, slot: u32, out: &mut [u8]) -> Result<usize, u32> {
        let mut current = slot;
        let mut len = ROOT_PATH.len();
        for _ in 0..MAX_NODES {
            if current == ROOT {
                break;
            }
            current = self.node(current)?.parent;
            len += 3;
        }
        if current != ROOT {
            return Err(INVALID);
        }
        self.node(ROOT)?;
        let out = out.get_mut(..len).ok_or(TOO_LARGE)?;
        out[..ROOT_PATH.len()].copy_from_slice(ROOT_PATH);
        let mut current = slot;
        let mut end = len;
        while current != ROOT {
            let node = self.node(current)?;
            let sign = self.sign(self.node(node.parent)?, node.ticket);
            out[end - 3] = (0xe0 | (sign >> 12)) as u8;
            out[end - 2] = (0x80 | ((sign >> 6) & 0x3f)) as u8;
            out[end - 1] = (0x80 | (sign & 0x3f)) as u8;
            end -= 3;
            current = node.parent;
        }
        Ok(len)
    }

    pub fn label(&self, slot: u32) -> Result<&[u8], u32> {
        let node = self.node(slot)?;
        Ok(&node.label[..node.label_len as usize])
    }

    pub fn parent(&self, slot: u32) -> Result<u32, u32> {
        let node = self.node(slot)?;
        if slot == ROOT {
            return Err(INVALID);
        }
        Ok(node.parent)
    }

    pub fn identity(&self, slot: u32) -> Result<([u8; 32], u32), u32> {
        let node = self.node(slot)?;
        // A bijective encoding of the volume seed, allocation serial and domain.
        // Deva IDs identify objects; they never confer permissions.
        let mut left = self.seed;
        let mut right = [node.serial, 0x4445_5641, 0x4441_4f46, 1];
        for round in 0..8u32 {
            let mut mixed = [0; 4];
            for i in 0..4 {
                mixed[i] = left[i]
                    ^ right[i]
                        .wrapping_add(right[(i + 1) % 4].rotate_left(13))
                        .rotate_left(7 + round + i as u32)
                        .wrapping_add(0x9e37_79b9u32.wrapping_mul(round + 1));
            }
            left = right;
            right = mixed;
        }
        let mut id = [0; 32];
        for (chunk, word) in id.chunks_exact_mut(4).zip(left.into_iter().chain(right)) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok((id, node.version))
    }

    pub fn child(&self, who: u32, parent: u32, from: u32) -> Option<u32> {
        self.check_read(who, parent).ok()?;
        (from.max(1)..MAX_NODES as u32).find(|&slot| {
            self.node(slot)
                .is_ok_and(|node| node.parent == parent && Self::readable(node, who))
        })
    }

    pub fn validate(&self) -> bool {
        let root = &self.nodes[ROOT as usize];
        if self.next_serial < 2
            || root.serial != 1
            || root.parent != ROOT
            || root.ticket != 0
            || root.owner != 0
            || root.version != 1
            || root.data_len != 0
            || root.label_len as usize != ROOT_LABEL.len()
            || &root.label[..ROOT_LABEL.len()] != ROOT_LABEL
            || root.readers.iter().any(|&reader| reader != 0)
        {
            return false;
        }

        for (slot, node) in self.nodes.iter().enumerate() {
            if node.serial == 0 {
                // Dead slots will be reused. Require exactly the initialized
                // representation so a snapshot cannot carry hidden state forward.
                let bytes = unsafe {
                    core::slice::from_raw_parts(
                        (node as *const Node).cast::<u8>(),
                        core::mem::size_of::<Node>(),
                    )
                };
                if bytes.iter().any(|&byte| byte != 0) {
                    return false;
                }
                continue;
            }
            if node.serial >= self.next_serial
                || node.version == 0
                || node.cursor as usize > TICKETS
                || node.data_len as usize > MAX_BLOB_BYTES
                || !node.layout.valid(node.data_len as usize)
                || node.label_len as usize > MAX_LABEL_BYTES
                || Self::validate_label(&node.label[..node.label_len as usize]).is_err()
                || node.data[node.data_len as usize..]
                    .iter()
                    .any(|&byte| byte != 0)
                || node.label[node.label_len as usize..]
                    .iter()
                    .any(|&byte| byte != 0)
            {
                return false;
            }
            if slot != ROOT as usize {
                let Ok(parent) = self.node(node.parent) else {
                    return false;
                };
                if node.ticket as usize >= TICKETS || node.ticket >= parent.cursor
                    || parent.children[node.ticket as usize] != slot as u32
                    // A child is always created after its parent. This excludes cycles.
                    || parent.serial >= node.serial
                {
                    return false;
                }
            }
            for (i, &reader) in node.readers.iter().enumerate() {
                if reader != 0 && (reader == node.owner || node.readers[..i].contains(&reader)) {
                    return false;
                }
            }
            for (ticket, &child) in node.children.iter().enumerate() {
                if child == ROOT {
                    continue;
                }
                let Ok(next) = self.node(child) else {
                    return false;
                };
                if ticket >= node.cursor as usize
                    || next.parent != slot as u32
                    || next.ticket as usize != ticket
                {
                    return false;
                }
            }
            for old in &self.nodes[..slot] {
                if old.serial == node.serial
                    || (slot != ROOT as usize
                        && old.serial > 1
                        && old.parent == node.parent
                        && old.label == node.label)
                {
                    return false;
                }
            }
        }
        true
    }

    pub fn validate_principals(&self, max_app: u32) -> bool {
        // Installed application IDs are contiguous. ID zero is the terminal for
        // owners and the unused entry for readers.
        self.nodes
            .iter()
            .filter(|node| node.serial != 0)
            .all(|node| {
                node.owner <= max_app && node.readers.iter().all(|&reader| reader <= max_app)
            })
    }
}
