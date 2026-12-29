import { useCallback, useEffect, useRef, useState } from 'react';
import { imageDataset, loadImagePairs, matchImagePairs, MAX_TENSOR_VALUES,
  type ImageRequest, type PairRequest, type Tensor, type Value } from '@gradflow/core';
import ImageLibrary from './ImageLibrary';
import './imagePicker.css';

interface Props {
  request: ImageRequest;
  accept: (value: Value) => void;
  cancel: () => void;
}

type DatasetRequest = Extract<ImageRequest, { kind: 'dataset' }>;
type Size = { width: number; height: number };
type Photo = { name: string; image: Tensor };
type Group = { name: string; photos: Photo[] };
const types = 'image/png,image/jpeg,.png,.jpg,.jpeg';

/** Decode only user-selected content. Composite transparent PNGs onto white before dropping alpha. */
function capture(source: CanvasImageSource, sourceWidth: number, sourceHeight: number, size?: Size): Tensor {
  if (!sourceWidth || !sourceHeight) throw new Error('Wait for a complete image and try again.');
  const ratio = Math.min(1, 1024 / Math.max(sourceWidth, sourceHeight));
  const canvas = document.createElement('canvas');
  const width = canvas.width = size?.width ?? Math.max(1, Math.round(sourceWidth * ratio));
  const height = canvas.height = size?.height ?? Math.max(1, Math.round(sourceHeight * ratio));
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Image processing is unavailable in this browser.');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, width, height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(source, 0, 0, width, height);
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const data = new Int32Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) {
    data[j++] = rgba[i];
    data[j++] = rgba[i + 1];
    data[j++] = rgba[i + 2];
  }
  return { kind: 'tensor', data, shape: [height, width, 3], dtype: 'int32' };
}

async function bitmapOf(file: File, mask = false): Promise<ImageBitmap> {
  const bytes = new Uint8Array(await file.slice(0, 8).arrayBuffer());
  const png = [137, 80, 78, 71, 13, 10, 26, 10].every((v, i) => bytes[i] === v);
  const jpeg = bytes[0] === 255 && bytes[1] === 216 && bytes[2] === 255;
  if (!png && !jpeg) throw new Error(`${file.name} is not a PNG or JPEG.`);
  if (mask && !png) throw new Error(file.name + ' must be a lossless PNG mask.');
  try {
    return await createImageBitmap(file, mask ? { colorSpaceConversion: 'none' } : {});
  } catch {
    throw new Error(`Could not open ${file.name}. Choose a valid PNG or JPEG.`);
  }
}

async function decode(file: File, size?: Size): Promise<Photo> {
  const bitmap = await bitmapOf(file);
  try {
    return { name: file.name, image: capture(bitmap, bitmap.width, bitmap.height, size) };
  } finally {
    bitmap.close();
  }
}

/** Read the unscaled RGBA planes. The core applies one sampling grid to both. */
async function readPixels(file: File, mask: boolean) {
  const bitmap = await bitmapOf(file, mask);
  const canvas = document.createElement('canvas');
  try {
    const { width, height } = bitmap;
    if (width * height > 16_777_216) throw new Error('Use images up to 16 megapixels. Check ' + file.name + '.');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Image processing is unavailable in this browser.');
    ctx.drawImage(bitmap, 0, 0);
    return ctx.getImageData(0, 0, width, height);
  } finally {
    bitmap.close();
    canvas.width = canvas.height = 0;
  }
}

function PairCollection({ request, accept }: { request: PairRequest; accept: Props['accept'] }) {
  const [images, chooseImages] = useState<File[]>([]);
  const [masks, chooseMasks] = useState<File[]>([]);
  const [error, warn] = useState('');
  const [progress, update] = useState('');
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const input = (mask: boolean) => {
    const files = mask ? masks : images;
    const change = (list: FileList | null) => {
      if (!list?.length || progress) return;
      warn('');
      (mask ? chooseMasks : chooseImages)(Array.from(list));
    };
    return <label className="image-drop image-pair" onDragOver={e => e.preventDefault()}
      onDrop={e => { e.preventDefault(); change(e.dataTransfer.files); }}>
      <strong>{mask ? 'PNG masks' : 'PNG or JPEG images'} · {files.length}</strong>
      <input type="file" multiple accept={mask ? 'image/png,.png' : types} disabled={!!progress}
        aria-label={mask ? 'Segmentation masks' : 'Segmentation images'}
        onChange={e => { change(e.target.files); e.target.value = ''; }} />
      <span>{files.length ? files.slice(0, 2).map(f => f.name).join(', ') + (files.length > 2 ? ' …' : '')
        : 'Choose or drop files'}</span>
    </label>;
  };
  let issue = '';
  if (images.length && masks.length) {
    try { matchImagePairs(images, masks); }
    catch (e) { issue = (e as Error).message; }
  }
  const submit = async () => {
    warn('');
    let done = 0;
    try {
      const pairs = await loadImagePairs(request, images, masks, async (file, mask) => {
        if (!mounted.current) throw new Error('Canceled.');
        if (!mask) update('Reading pair ' + (++done) + ' of ' + images.length + '…');
        return readPixels(file, mask);
      });
      if (mounted.current) accept(pairs);
    } catch (e) { if (mounted.current) warn((e as Error).message); }
    finally { if (mounted.current) update(''); }
  };
  return <>
    <p>Match names such as lake.jpg and lake.png or lake_mask.png. Use the same original dimensions for each pair.</p>
    <p>{request.mask === 'binary' ? 'Black is background. Other gray levels and white are foreground.'
      : 'Use grayscale PNGs with the class ID as each pixel value, starting at 0.'} Transparent pixels are ignored.</p>
    {input(false)}
    {input(true)}
    {(issue || error) && <p role="alert">{issue || error}</p>}
    <p>Both files use nearest-neighbor resizing to {request.width} × {request.height}.
      {' '}Inputs are {request.channels === 'rgb' ? 'RGB' : 'grayscale'} scaled to 0–1.</p>
    <div className="image-actions">
      <button className="run-btn" type="button" disabled={!!progress || !!issue || !images.length || !masks.length}
        onClick={() => void submit()}>Use pairs</button>
      <span role="status">{progress || (!issue && images.length && masks.length ? images.length + ' matched' : '')}</span>
    </div>
  </>;
}

function Preview({ photo }: { photo: Photo }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const { image, name } = photo;
  const [height, width] = image.shape;
  useEffect(() => {
    const ctx = ref.current?.getContext('2d');
    if (!ctx) return;
    const frame = ctx.createImageData(width, height);
    for (let i = 0, j = 0; i < frame.data.length; i += 4) {
      frame.data[i] = image.data[j++];
      frame.data[i + 1] = image.data[j++];
      frame.data[i + 2] = image.data[j++];
      frame.data[i + 3] = 255;
    }
    ctx.putImageData(frame, 0, 0);
  }, [image, width, height]);
  return <canvas ref={ref} width={width} height={height} aria-label={name} title={name} />;
}

function Single({ accept }: Pick<Props, 'accept'>) {
  const field = useRef<HTMLInputElement>(null);
  const [photo, setPhoto] = useState<Photo>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const read = async (file?: File) => {
    if (!file || busy) return;
    setError('');
    setPhoto(undefined);
    setBusy(true);
    try { setPhoto(await decode(file)); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  };
  return (
    <>
      <input ref={field} type="file" accept={types} hidden aria-label="Choose one image" onChange={event => {
        void read(event.target.files?.[0]);
        event.target.value = '';
      }} />
      <button type="button" className="image-drop" disabled={busy} onClick={() => field.current?.click()}
        onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void read(e.dataTransfer.files[0]); }}>
        {photo && <Preview photo={photo} />}
        <strong>{busy ? 'Reading…' : photo ? 'Choose another image' : 'Choose or drop an image'}</strong>
        <span>{photo ? `${photo.name} · ${photo.image.shape[1]} × ${photo.image.shape[0]}` : 'PNG or JPEG · up to 1024 px on the longest side'}</span>
      </button>
      {error && <p role="alert">{error}</p>}
      {photo && <button type="button" className="run-btn" onClick={() => accept(photo.image)}>Use image</button>}
    </>
  );
}

function Camera({ accept, cancel }: Pick<Props, 'accept' | 'cancel'>) {
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream>();
  const token = useRef(0);
  const [status, setStatus] = useState<'idle' | 'opening' | 'live'>('idle');
  const [error, setError] = useState('');

  const release = useCallback(() => {
    token.current++;
    stream.current?.getTracks().forEach(track => track.stop());
    stream.current = undefined;
    if (video.current) video.current.srcObject = null;
  }, []);
  const stop = useCallback(() => {
    release();
    setStatus('idle');
  }, [release]);

  useEffect(() => {
    const hide = () => { if (document.hidden) stop(); };
    document.addEventListener('visibilitychange', hide);
    window.addEventListener('pagehide', stop);
    return () => {
      document.removeEventListener('visibilitychange', hide);
      window.removeEventListener('pagehide', stop);
      release();
    };
  }, [release, stop]);

  const start = async () => {
    setError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access needs a supported browser on localhost or HTTPS.');
      return;
    }
    const session = ++token.current;
    setStatus('opening');
    try {
      const current = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: 'user' } });
      // A late permission grant must never reactivate a dismissed prompt.
      if (token.current !== session || !video.current || document.hidden) {
        current.getTracks().forEach(track => track.stop());
        return;
      }
      stream.current = current;
      current.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (token.current === session) stop();
      }, { once: true }));
      video.current.srcObject = current;
      await video.current.play();
      if (token.current === session) setStatus('live');
    } catch (e) {
      if (token.current !== session) return;
      stop();
      setError((e as Error).name === 'NotAllowedError'
        ? 'Camera access was denied. Allow it in your browser settings to try again.'
        : 'No camera available. Check the connection and close other camera apps.');
    }
  };

  const takePhoto = () => {
    const v = video.current;
    if (!v || !stream.current) return;
    try {
      const image = capture(v, v.videoWidth, v.videoHeight);
      stop();
      accept(image);
    } catch (e) {
      stop();
      setError((e as Error).message);
    }
  };
  return (
    <>
      <p>Start the camera to preview a frame. Only the photo you take goes to the program. No audio is requested.</p>
      <video ref={video} muted playsInline hidden={status !== 'live'} aria-label="Camera preview" />
      {error && <p role="alert">{error}</p>}
      <div className="image-actions">
        {status === 'idle' ? (
          <button type="button" className="run-btn" onClick={start}>Start camera</button>
        ) : (
          <>
            <button type="button" className="run-btn" disabled={status !== 'live'} onClick={takePhoto}>
              {status === 'live' ? 'Take photo' : 'Opening…'}
            </button>
            <button type="button" className="tool-btn" onClick={stop}>Stop camera</button>
          </>
        )}
        <button type="button" className="link-btn" onClick={() => { stop(); cancel(); }}>Cancel</button>
      </div>
    </>
  );
}

function Collection({ request, accept }: { request: DatasetRequest; accept: Props['accept'] }) {
  const [groups, setGroups] = useState<Group[]>([{ name: 'Class A', photos: [] }, { name: 'Class B', photos: [] }]);
  const [progress, setProgress] = useState('');
  const [error, setError] = useState('');
  const target = useRef(0);
  const field = useRef<HTMLInputElement>(null);
  const folder = useRef<HTMLInputElement | null>(null);
  const active = useRef(false);
  const count = groups.reduce((n, group) => n + group.photos.length, 0);
  const max = Math.floor(MAX_TENSOR_VALUES / (request.width * request.height * 3));

  useEffect(() => {
    active.current = true;
    return () => { active.current = false; };
  }, []);

  const add = async (files: File[], index?: number) => {
    if (progress || !files.length) return;
    setError('');
    const folders = index === undefined;
    if (folders) files = files.filter(f => /\.(png|jpe?g)$/i.test(f.name));
    if (!files.length) { setError('Choose a folder containing PNG or JPEG files.'); return; }
    if (files.length + count > max) { setError(`At this size you can use up to ${max} images in total. Reduce the width or height for more.`); return; }
    const next = groups.map(group => ({ name: group.name, photos: group.photos.slice() }));
    try {
      for (const [i, file] of files.entries()) {
        if (!active.current) return;
        setProgress(`Reading ${i + 1} of ${files.length}…`);
        let group = index != null ? next[index] : undefined;
        if (folders) {
          const parts = file.webkitRelativePath.split('/');
          const label = parts.at(-2);
          if (!label || parts.length < 3) throw new Error('Choose a parent folder with one subfolder per class.');
          group = next.find(g => g.name === label);
          if (!group) {
            group = { name: label, photos: [] };
            next.push(group);
          }
        }
        group!.photos.push(await decode(file, request));
      }
      const filled = folders ? next.filter(g => g.photos.length) : next;
      if (filled.length === 1) filled.push({ name: 'Class B', photos: [] });
      setGroups(filled);
    } catch (e) { setError((e as Error).message); }
    finally { setProgress(''); }
  };

  const update = (index: number, row: Group) => {
    setError('');
    setGroups(prev => prev.map((g, i) => i === index ? row : g));
  };
  const submit = () => {
    try {
      const entries = groups.map(g => ({ label: g.name, images: g.photos.map(p => p.image) }));
      accept(imageDataset(entries, request.width, request.height, request.blockId));
    } catch (e) { setError((e as Error).message); }
  };
  return (
    <>
      <p>Name each class and add a few different photos of it. PNG and JPEG files are resized to {request.width} × {request.height} RGB.</p>
      <input hidden ref={field} type="file" accept={types} multiple aria-label="Select class images"
        onChange={e => { void add(Array.from(e.target.files ?? []), target.current); e.target.value = ''; }} />
      <input hidden ref={el => { el?.setAttribute('webkitdirectory', ''); folder.current = el; }}
        type="file" multiple aria-label="Choose class folders"
        onChange={e => { void add(Array.from(e.target.files ?? [])); e.target.value = ''; }} />
      <button type="button" className="link-btn" disabled={!!progress} onClick={() => folder.current?.click()}>
        Import a folder with one subfolder per class
      </button>
      {groups.map((group, i) => (
        <fieldset key={i} className="image-class" disabled={!!progress}
          onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); void add(Array.from(e.dataTransfer.files), i); }}>
          <legend>Class {i + 1} · {group.photos.length} images</legend>
          <div className="image-actions">
            <input aria-label={`Name of class ${i + 1}`} value={group.name}
              onChange={e => update(i, { ...group, name: e.target.value })} />
            <button type="button" className="small-btn" onClick={() => { target.current = i; field.current?.click(); }}>+ Images</button>
            {groups.length > 2 && <button type="button" className="link-btn" aria-label={`Remove class ${i + 1}`}
              onClick={() => { setError(''); setGroups(groups.filter((_, n) => n !== i)); }}>Remove</button>}
          </div>
          {group.photos.length > 0 && (
            <div className="image-grid">
              {group.photos.slice(0, 12).map((photo, j) => (
                <button type="button" key={j} title={`Remove ${photo.name}`} aria-label={`Remove ${photo.name}`}
                  onClick={() => update(i, { ...group, photos: group.photos.filter((_, n) => n !== j) })}>
                  <Preview photo={photo} /><span aria-hidden="true">×</span>
                </button>
              ))}
              {group.photos.length > 12 && <span>+{group.photos.length - 12}</span>}
              <button type="button" className="link-btn" onClick={() => update(i, { ...group, photos: [] })}>Clear</button>
            </div>
          )}
        </fieldset>
      ))}
      <button type="button" className="tool-btn" disabled={!!progress} onClick={() => {
        setError('');
        setGroups([...groups, { name: 'Class ' + (groups.length + 1), photos: [] }]);
      }}>+ Add class</button>
      {error && <p role="alert">{error}</p>}
      <div className="image-actions">
        <button type="button" className="run-btn" onClick={submit} disabled={!!progress || groups.some(g => !g.photos.length)}>
          Use dataset
        </button>
        <span role="status">{progress || `${count} images · ${groups.length} classes`}</span>
      </div>
    </>
  );
}

export function ImageBrowser({back}:{back:()=>void}) {
  return <section className="image-picker">
    <div className="image-actions"><h3>Image datasets</h3><button className="tool-btn" onClick={back}>Back to Files</button></div>
    <ImageLibrary request={{kind:'loader',blockId:'images',width:32,height:32,batch:16,seed:42,validation:0,test:0,shuffle:true,cache:32}}
      decode={decode} back={back}/>
  </section>;
}

export default function ImagePicker({ request, accept, cancel }: Props) {
  const title = request.kind === 'loader' ? 'Image loader' : request.kind === 'pairs' ? 'Images and masks' : request.kind === 'dataset' ? 'Label images'
    : request.kind === 'camera' ? 'Take a photo' : 'Choose an image';
  return (
    <section className="image-picker" aria-label={title} key={request.blockId}>
      <div className="image-actions">
        <h3>{title}</h3>
        {request.kind !== 'camera' && <button type="button" className="link-btn" onClick={cancel}>Cancel</button>}
      </div>
      {request.kind === 'loader' ? <ImageLibrary request={request} decode={decode} accept={accept}/>
        : request.kind === 'pairs' ? <PairCollection request={request} accept={accept} />
        : request.kind === 'dataset' ? <Collection request={request} accept={accept} />
        : request.kind === 'camera' ? <Camera accept={accept} cancel={cancel} /> : <Single accept={accept} />}
      <p className="image-privacy">Images are processed locally in this tab.</p>
    </section>
  );
}
