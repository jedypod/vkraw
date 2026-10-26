//! Copy mapped little-endian GPU samples into owned CPU storage.
use rayon::prelude::*;

#[cfg(any(target_endian = "little", test))]
const COPY_CHUNK_SAMPLES: usize = 256 * 1024;

/// The samples, and whether all of them are finite: each chunk is checked
/// while it is still in cache, rather than in a second pass over the plane.
pub(crate) fn copy_plane(bytes: &[u8]) -> (Vec<f32>, bool) {
    let finite = |samples: &[f32]| samples.iter().all(|v| v.is_finite());
    #[cfg(target_endian = "little")]
    {
        let source = bytemuck::cast_slice::<u8, f32>(bytes);
        if source.len() < COPY_CHUNK_SAMPLES {
            return (source.to_vec(), finite(source));
        }
        // Large zeroed allocations use demand-zero pages. Fault those pages
        // and copy disjoint chunks on the caller's shared Rayon pool.
        let mut data = vec![0.; source.len()];
        let all_finite = data
            .par_chunks_mut(COPY_CHUNK_SAMPLES)
            .zip(source.par_chunks(COPY_CHUNK_SAMPLES))
            .map(|(destination, source)| {
                destination.copy_from_slice(source);
                finite(destination)
            })
            // Not `all`: it would stop copying at the first nonfinite chunk.
            .reduce(|| true, |a, b| a && b);
        (data, all_finite)
    }
    #[cfg(target_endian = "big")]
    {
        let data: Vec<f32> = bytes
            .par_chunks_exact(4)
            .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
            .collect();
        let all_finite = data.par_chunks(COPY_CHUNK_SAMPLES).all(finite);
        (data, all_finite)
    }
}

/// Copy mapped little-endian binary16 bit patterns, as [`copy_plane`].
pub(crate) fn copy_half_plane(bytes: &[u8]) -> Vec<u16> {
    #[cfg(target_endian = "little")]
    {
        let source = bytemuck::cast_slice::<u8, u16>(bytes);
        if source.len() < COPY_CHUNK_SAMPLES {
            return source.to_vec();
        }
        let mut data = vec![0; source.len()];
        data.par_chunks_mut(COPY_CHUNK_SAMPLES)
            .zip(source.par_chunks(COPY_CHUNK_SAMPLES))
            .for_each(|(destination, source)| destination.copy_from_slice(source));
        data
    }
    #[cfg(target_endian = "big")]
    {
        bytes
            .par_chunks_exact(2)
            .map(|v| u16::from_le_bytes([v[0], v[1]]))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downloads_preserve_sample_bits_across_chunk_boundaries() {
        let bits: [u32; 9] = [
            0, 0x80000000, 1, 0x807fffff, 0x3f800000, 0xc6000000, 0x7f800000, 0xff800000,
            0x7fc01234,
        ];
        for length in [
            COPY_CHUNK_SAMPLES - 1,
            COPY_CHUNK_SAMPLES,
            COPY_CHUNK_SAMPLES + 1,
            COPY_CHUNK_SAMPLES * 3 + 17,
        ] {
            // u32 storage provides the same alignment as a mapped GPU buffer.
            let source: Vec<_> = (0..length).map(|i| bits[i % bits.len()].to_le()).collect();
            let (output, finite) = copy_plane(bytemuck::cast_slice(&source));
            assert!(!finite);
            assert!(copy_plane(bytemuck::cast_slice(&vec![1f32; length])).1);
            assert_eq!(output.len(), length);
            for (i, value) in output.into_iter().enumerate() {
                assert_eq!(value.to_bits(), bits[i % bits.len()]);
            }
        }
    }
}
