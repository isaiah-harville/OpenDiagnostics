import type { ModelSummary, UploadFormat } from '#lib/contract.ts';

// The file names each format usually has. The inference service reads the format from the
// file's bytes; this only catches the wrong kind of file before it is sent.
const EXTENSIONS: Record<UploadFormat, string[]> = {
  PNG: ['.png'],
  JPEG: ['.jpg', '.jpeg'],
  TIFF: ['.tif', '.tiff'],
  DICOM: ['.dcm', '.dicom'],
  NIfTI: ['.nii', '.nii.gz'],
  'DICOM series (.zip)': ['.zip'],
  'MetaImage (.zip)': ['.zip'],
  '.npy': ['.npy', '.npy.gz'],
};

export type Accepts = ModelSummary['accepts'];

export type UploadCheck = { ok: true } | { ok: false; status: 400 | 413 | 415; message: string };

export function acceptAttribute(accepts: Accepts): string {
  return [...new Set(accepts.formats.flatMap((f) => EXTENSIONS[f]))].join(',');
}

export function formatList(accepts: Accepts): string {
  const formats = accepts.formats;
  if (formats.length < 2) return formats.join('');
  return `${formats.slice(0, -1).join(', ')} or ${formats.at(-1)}`;
}

function matches(name: string, accepts: Accepts): boolean {
  const lower = name.toLowerCase();
  // DICOM files are often saved without an extension.
  if (accepts.formats.includes('DICOM') && !lower.slice(1).includes('.')) return true;
  return accepts.formats.some((f) => EXTENSIONS[f].some((ext) => lower.endsWith(ext)));
}

export function checkUpload(file: { size: number; name: string }, accepts: Accepts): UploadCheck {
  const formats = formatList(accepts);
  if (file.size === 0) {
    return { ok: false, status: 400, message: `Choose a file to upload: ${formats}.` };
  }
  if (!matches(file.name, accepts)) {
    return { ok: false, status: 415, message: `This model reads ${formats}.` };
  }
  if (file.size > accepts.maxBytes) {
    return {
      ok: false,
      status: 413,
      message: `The file is ${formatMegabytes(file.size)}. The limit is ${formatMegabytes(accepts.maxBytes)}.`,
    };
  }
  return { ok: true };
}

export function formatMegabytes(bytes: number): string {
  const megabytes = bytes / 1024 / 1024;
  return `${Number.isInteger(megabytes) ? megabytes : megabytes.toFixed(1)} MB`;
}
