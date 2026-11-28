import { describe, expect, it } from 'vitest';
import { acceptAttribute, checkUpload, formatList } from './upload.ts';

const MB = 1024 * 1024;
const images = {
  formats: ['PNG', 'JPEG', 'TIFF', 'DICOM'] as const,
  maxBytes: 95 * MB,
  note: null,
};
const volumes = {
  formats: ['NIfTI', 'DICOM series (.zip)', 'MetaImage (.zip)'] as const,
  maxBytes: 95 * MB,
  note: null,
};
const file = (name: string, size = 10) => ({ name, size });

describe('checkUpload', () => {
  it('accepts every image format up to the cap, and DICOM files without an extension', () => {
    for (const name of ['a.png', 'a.JPG', 'a.jpeg', 'a.tif', 'a.tiff', 'a.dcm', 'IM00001']) {
      expect(checkUpload(file(name), { ...images, formats: [...images.formats] })).toEqual({
        ok: true,
      });
    }
    expect(
      checkUpload(file('a.png', 95 * MB), { ...images, formats: [...images.formats] }),
    ).toEqual({
      ok: true,
    });
  });

  it('rejects a file one byte over the cap with 413 and says the limit', () => {
    expect(
      checkUpload(file('a.png', 95 * MB + 1), { ...images, formats: [...images.formats] }),
    ).toEqual({
      ok: false,
      status: 413,
      message: 'The file is 95.0 MB. The limit is 95 MB.',
    });
  });

  it('rejects other formats with 415 and an empty file with 400', () => {
    const accepts = { ...images, formats: [...images.formats] };
    expect(checkUpload(file('a.webp'), accepts)).toMatchObject({ ok: false, status: 415 });
    expect(checkUpload(file('a.png', 0), accepts)).toMatchObject({ ok: false, status: 400 });
  });

  it('takes NIfTI and zips for a volume model and refuses an image or a bare .npy', () => {
    const accepts = { ...volumes, formats: [...volumes.formats] };
    for (const name of ['ct.nii', 'ct.NII.GZ', 'series.zip']) {
      expect(checkUpload(file(name), accepts)).toEqual({ ok: true });
    }
    expect(checkUpload(file('ct.png'), accepts)).toMatchObject({ ok: false, status: 415 });
    expect(checkUpload(file('ct.npy'), accepts)).toMatchObject({
      ok: false,
      message: 'This model reads NIfTI, DICOM series (.zip) or MetaImage (.zip).',
    });
  });
});

describe('acceptAttribute', () => {
  it('lists each extension once for the file picker', () => {
    expect(acceptAttribute({ ...volumes, formats: [...volumes.formats] })).toBe(
      '.nii,.nii.gz,.zip',
    );
    expect(formatList({ ...images, formats: ['PNG'] })).toBe('PNG');
  });
});
