// Video files at an exact frame rate: the browser's own encoder (WebCodecs) and small writers for the two
// containers, MP4 (H.264: slides, phones) and WebM (VP9 or VP8). Faster than real time and without gaps.

// ------------------------------------------------------------------- WebM

const join = (parts) => { const size = parts.reduce((sum, part) => sum + part.length, 0), all = new Uint8Array(size); let at = 0; for (const part of parts) { all.set(part, at); at += part.length; } return all; };
const text = (value) => new TextEncoder().encode(value);
const number = (value) => { const bytes = []; do { bytes.unshift(value % 256); value = Math.floor(value / 256); } while (value > 0); return Uint8Array.from(bytes); };
const real = (value) => { const bytes = new Uint8Array(8); new DataView(bytes.buffer).setFloat64(0, value); return bytes; };
const identifier = (id) => number(id);
const length = (n) => { const bytes = new Uint8Array(8); bytes[0] = 1; for (let i = 7; i > 0; i -= 1) { bytes[i] = n % 256; n = Math.floor(n / 256); } return bytes; };
/** An EBML element; the content is bytes or a list of elements. */
const element = (id, content) => { const body = Array.isArray(content) ? join(content) : content; return join([identifier(id), length(body.length), body]); };

export function webm({ chunks, width, height, fps, codec }) {
  const time = (index) => Math.round((1000 * index) / fps), clusters = [], cues = [];
  const head = element(0x1a45dfa3, [element(0x4286, number(1)), element(0x42f7, number(1)), element(0x42f2, number(4)), element(0x42f3, number(8)), element(0x4282, text('webm')), element(0x4287, number(4)), element(0x4285, number(2))]);
  const about = element(0x1549a966, [element(0x2ad7b1, number(1e6)), element(0x4489, real(time(chunks.length))), element(0x4d80, text('biolgca Studio')), element(0x5741, text('biolgca Studio'))]);
  const tracks = element(0x1654ae6b, [element(0xae, [element(0xd7, number(1)), element(0x73c5, number(1)), element(0x9c, number(0)), element(0x86, text(codec.startsWith('vp8') ? 'V_VP8' : 'V_VP9')), element(0x83, number(1)),
    element(0x23e383, number(Math.round(1e9 / fps))), element(0xe0, [element(0xb0, number(width)), element(0xba, number(height))])])]);
  let at = about.length + tracks.length, start = 0;
  while (start < chunks.length) {   // a cluster starts at a key frame, so that players can jump there
    let end = start + 1;
    while (end < chunks.length && !chunks[end].key && time(end) - time(start) < 30000) end += 1;
    const blocks = [element(0xe7, number(time(start)))];
    for (let i = start; i < end; i += 1) { const relative = time(i) - time(start); blocks.push(element(0xa3, join([Uint8Array.of(0x81, relative >> 8, relative & 255, chunks[i].key ? 0x80 : 0), chunks[i].data]))); }
    const cluster = element(0x1f43b675, blocks);
    if (chunks[start].key) cues.push(element(0xbb, [element(0xb3, number(time(start))), element(0xb7, [element(0xf7, number(1)), element(0xf1, number(at))])]));
    clusters.push(cluster); at += cluster.length; start = end;
  }
  return new Blob([head, element(0x18538067, [about, tracks, ...clusters, element(0x1c53bb6b, cues)])], { type: 'video/webm' });
}

// -------------------------------------------------------------------- MP4

const u16 = (...values) => Uint8Array.from(values.flatMap((value) => [(value >> 8) & 255, value & 255]));
const u32 = (...values) => Uint8Array.from(values.flatMap((value) => [(value >>> 24) & 255, (value >>> 16) & 255, (value >>> 8) & 255, value & 255]));
const box = (name, ...content) => { const body = join(content); return join([u32(body.length + 8), text(name), body]); };
const MATRIX = u32(0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000);

/** `description`: the decoder configuration that the H.264 encoder gives (avcC). */
export function mp4({ chunks, width, height, fps, codec, description }) {
  const scale = 90000, tick = Math.round(scale / fps), duration = tick * chunks.length, size = u16(width, height);
  const visual = [new Uint8Array(6), u16(1), new Uint8Array(16), size, u32(0x480000, 0x480000, 0), u16(1), new Uint8Array(32), u16(24, 0xffff)];
  const entry = codec.startsWith('avc1') ? box('avc1', ...visual, box('avcC', new Uint8Array(description)))
    : box('vp09', ...visual, box('vpcC', u32(0x1000000), Uint8Array.of(0, 41, 0x82, 1, 1, 1, 0, 0)));
  const keys = chunks.flatMap((chunk, index) => (chunk.key ? [index + 1] : []));
  const kind = box('ftyp', text('isom'), u32(512), text('isomiso2mp41'));
  const table = (offset) => box('stbl', box('stsd', u32(0, 1), entry), box('stts', u32(0, 1, chunks.length, tick)), box('stss', u32(0, keys.length, ...keys)),
    box('stsc', u32(0, 1, 1, chunks.length, 1)), box('stsz', u32(0, 0, chunks.length, ...chunks.map((chunk) => chunk.data.length))), box('stco', u32(0, 1, offset)));
  const movie = (offset) => box('moov',
    box('mvhd', u32(0, 0, 0, scale, duration, 0x10000), u16(0x100, 0), u32(0, 0), MATRIX, new Uint8Array(24), u32(2)),
    box('trak', box('tkhd', u32(3, 0, 0, 1, 0, duration, 0, 0), u16(0, 0, 0, 0), MATRIX, u32(width * 65536, height * 65536)),
      box('mdia', box('mdhd', u32(0, 0, 0, scale, duration), u16(0x55c4, 0)), box('hdlr', u32(0, 0), text('vide'), new Uint8Array(12), text('biolgca\0')),
        box('minf', box('vmhd', u32(1, 0, 0)), box('dinf', box('dref', u32(0, 1), box('url ', u32(1)))), table(offset)))));
  const offset = kind.length + movie(0).length + 8, data = chunks.map((chunk) => chunk.data);
  return new Blob([kind, movie(offset), u32(8 + data.reduce((sum, item) => sum + item.length, 0)), text('mdat'), ...data], { type: 'video/mp4' });
}

// ---------------------------------------------------------------- encoder

const CODECS = { mp4: ['avc1.640033', 'avc1.4d0033', 'avc1.420033', 'avc1.42001f'], webm: ['vp09.00.41.08', 'vp8'] };

/** The first codec that this browser can write into `format`, or null. */
export async function codecFor(format, width, height, fps, bitrate) {
  if (typeof VideoEncoder === 'undefined') return null;
  for (const codec of CODECS[format]) {
    const config = { codec, width, height, framerate: fps, bitrate, latencyMode: 'quality', ...(format === 'mp4' ? { avc: { format: 'avc' } } : {}) };
    try { if ((await VideoEncoder.isConfigSupported(config)).supported) return config; } catch { /* the next one */ }
  }
  return null;
}

/** Writes pictures one after another: `await add(canvas)`, then `await finish()` gives the file. */
export class MovieWriter {
  constructor(format, config) {
    Object.assign(this, { format, config, chunks: [], count: 0, bytes: 0, failed: null, description: null });
    this.encoder = new VideoEncoder({
      output: (chunk, meta) => {
        const data = new Uint8Array(chunk.byteLength); chunk.copyTo(data);
        this.chunks.push({ data, key: chunk.type === 'key' }); this.bytes += data.length;
        if (meta?.decoderConfig?.description) { const from = meta.decoderConfig.description; this.description = from.buffer ? new Uint8Array(from.buffer, from.byteOffset, from.byteLength).slice() : new Uint8Array(from.slice(0)); }
      },
      error: (error) => { this.failed = error; },
    });
    this.encoder.configure(config);
  }

  async add(picture) {
    if (this.failed) throw this.failed;
    const { framerate } = this.config, frame = new VideoFrame(picture, { timestamp: Math.round((1e6 * this.count) / framerate), duration: Math.round(1e6 / framerate), alpha: 'discard' });
    this.encoder.encode(frame, { keyFrame: this.count % Math.max(1, Math.round(2 * framerate)) === 0 }); frame.close(); this.count += 1;
    while (this.encoder.encodeQueueSize > 4 && !this.failed) await new Promise((resolve) => { setTimeout(resolve, 4); });
  }

  async finish() {
    await this.encoder.flush(); this.encoder.close();
    if (this.failed) throw this.failed;
    const { width, height, framerate: fps, codec } = this.config;
    return (this.format === 'mp4' ? mp4 : webm)({ chunks: this.chunks, width, height, fps, codec, description: this.description });
  }

  cancel() { try { this.encoder.close(); } catch { /* closed already */ } }
}
