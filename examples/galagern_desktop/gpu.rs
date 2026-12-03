use super::{Galagern, abi::DESKTOP_GPU_SLOTS, success};
use serde_json::{Value, json};
use std::io;

#[derive(Default)]
pub(super) struct View {
    prefix: String,
}

impl View {
    pub fn open(&mut self, dao: &mut Galagern) -> io::Result<String> {
        let reply = success(dao.call("GPUINIT")?)?;
        let init: Value = serde_json::from_str(&reply).map_err(io::Error::other)?;
        self.prefix = init["prefix"]
            .as_str()
            .ok_or_else(|| io::Error::other("missing GPU resource prefix"))?
            .to_owned();
        Ok(reply)
    }

    pub fn copy(
        &self,
        dao: &mut Galagern,
        request: &str,
        view: &str,
        published_at: i64,
    ) -> io::Result<String> {
        let mut parts = request.split_ascii_whitespace().skip(1);
        let prefix = parts.next();
        let slot = parts
            .next()
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|&value| value < DESKTOP_GPU_SLOTS);
        let Some(slot) = slot.filter(|_| {
            !self.prefix.is_empty()
                && prefix == Some(self.prefix.as_str())
                && parts.next().is_none()
        }) else {
            return Err(io::Error::other("GPU client or slot is inactive"));
        };
        let atlas: Value = serde_json::from_str(view).map_err(io::Error::other)?;
        let version = atlas["版本"]
            .as_u64()
            .ok_or_else(|| io::Error::other("missing GPU atlas version"))?;
        success(dao.call(&format!("GPUPACK {slot}"))?)?;
        Ok(format!(
            "{}\n",
            json!({
                "version": version,
                "publishedAt": published_at,
            })
        ))
    }
}
