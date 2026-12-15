use anyhow::Result;
use candle_core::{Device, Tensor};
use memmap2::Mmap;
use std::fs::File;
use std::io::{BufWriter, Write};

pub enum TokenStorage {
    Vec(Vec<u32>),
    Mmap { mmap: Mmap, len: usize },
}

impl TokenStorage {
    pub fn len(&self) -> usize {
        match self {
            TokenStorage::Vec(v) => v.len(),
            TokenStorage::Mmap { len, .. } => *len,
        }
    }

    pub fn get(&self, idx: usize) -> u32 {
        match self {
            TokenStorage::Vec(v) => v[idx],
            TokenStorage::Mmap { mmap, .. } => {
                let off = idx * 4;
                u32::from_le_bytes([mmap[off], mmap[off + 1], mmap[off + 2], mmap[off + 3]])
            }
        }
    }
}

pub struct TextLoader {
    storage: TokenStorage,
    seq_len: usize,
    batch_size: usize,
    device: Device,
    pub cursor: usize,
}

impl TextLoader {
    pub fn compile_to_bin(
        txt_path: &str,
        tok: &crate::tokenizer::BpeTokenizer,
        bin_path: &str,
    ) -> Result<usize> {
        let text = std::fs::read_to_string(txt_path)?;
        let ids = tok.encode(&text);
        let file = File::create(bin_path)?;
        let mut writer = BufWriter::new(file);
        for &id in &ids {
            writer.write_all(&id.to_le_bytes())?;
        }
        writer.flush()?;
        Ok(ids.len())
    }

    pub fn from_file(
        path: &str,
        tok: &crate::tokenizer::BpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        device: &Device,
    ) -> Result<Self> {
        if path.ends_with(".bin") {
            let file = File::open(path)?;
            let mmap = unsafe { Mmap::map(&file)? };
            let len = mmap.len() / 4;
            println!(
                "DATA (MMAP STREAM): {} -> {} BPE tokens (~0 MB RAM)",
                path, len
            );
            Ok(Self {
                storage: TokenStorage::Mmap { mmap, len },
                seq_len,
                batch_size,
                device: device.clone(),
                cursor: 0,
            })
        } else {
            let text = std::fs::read_to_string(path)?;
            let ids = tok.encode(&text);
            println!(
                "DATA: encoded {} chars -> {} BPE tokens",
                text.chars().count(),
                ids.len()
            );
            Ok(Self {
                storage: TokenStorage::Vec(ids),
                seq_len,
                batch_size,
                device: device.clone(),
                cursor: 0,
            })
        }
    }

    pub fn from_builtin(
        tok: &crate::tokenizer::BpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        device: &Device,
    ) -> Result<Self> {
        let base = "Пользователь: Привет!\nАссистент: Привет! Чем я могу помочь?\n\n";
        let ids = tok.encode(&base.repeat(2000));
        Ok(Self {
            storage: TokenStorage::Vec(ids),
            seq_len,
            batch_size,
            device: device.clone(),
            cursor: 0,
        })
    }

    pub fn next_batch(&mut self) -> Result<Tensor> {
        let total = self.storage.len();
        let stride = self.seq_len + 1;
        let mut flat = Vec::with_capacity(self.batch_size * stride);
        for _ in 0..self.batch_size {
            if self.cursor + stride >= total {
                self.cursor = (self.cursor + 7) % (total / 4).max(1);
            }
            for k in 0..stride {
                flat.push(self.storage.get((self.cursor + k) % total));
            }
            self.cursor = (self.cursor + self.seq_len) % total.saturating_sub(stride).max(1);
        }
        Ok(Tensor::from_vec(
            flat,
            (self.batch_size, stride),
            &self.device,
        )?)
    }

    pub fn random_batch(&self) -> Result<Tensor> {
        let total = self.storage.len();
        let stride = self.seq_len + 1;
        let mut flat = Vec::with_capacity(self.batch_size * stride);
        let step = (total / (self.batch_size + 1)).max(1);
        for b in 0..self.batch_size {
            let start = (b * step) % total.saturating_sub(stride).max(1);
            for k in 0..stride {
                flat.push(self.storage.get((start + k) % total));
            }
        }
        Ok(Tensor::from_vec(
            flat,
            (self.batch_size, stride),
            &self.device,
        )?)
    }
}
