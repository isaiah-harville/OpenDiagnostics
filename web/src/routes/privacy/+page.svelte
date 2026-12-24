<script lang="ts">
import PolicySection from "#lib/components/PolicySection.svelte";
</script>

<svelte:head>
  <title>Privacy | OpenDiagnostics demo</title>
  <meta name="description" content="How the OpenDiagnostics demo handles images you upload." />
</svelte:head>

<article class="max-w-2xl">
  <h1 class="text-3xl font-semibold tracking-tight">Privacy</h1>
  <p class="mt-2 text-sm text-foreground-muted">
    Last updated <time datetime="2026-11-28">2026-11-28</time>
  </p>
  <p class="mt-4 text-lg">
    This site runs research models on medical images. Here is what happens to an image you upload
    and what we keep.
  </p>

  <PolicySection title="Images you upload">
    <p>
      Uploaded images are processed only in server memory for the length of the request, to compute
      the prediction. They are <strong>
        never written to disk, stored, logged, or used to train models</strong
      >, and they are gone when the response is sent.
    </p>
    <p>
      The result (the probabilities, boxes or outlines, and the images shown with them) goes back to
      your browser and is not kept on the server. A file is never unpacked to disk: a zip or gzip
      upload is read in memory too.
    </p>
  </PolicySection>

  <PolicySection title="What you may upload">
    <p>
      We accept PNG, JPEG and TIFF images, single DICOM files, DICOM series as a .zip, NIfTI (.nii,
      .nii.gz) volumes, MetaImage (.mhd with its .raw) as a .zip, and NumPy (.npy) arrays, up to 95
      MB each. Each model page lists what that model reads.
    </p>
    <p>
      Do not upload images with names, dates of birth, record numbers, or other identifiers, or
      images you do not have the right to share.
    </p>
    <p>
      The model reads only pixels or voxels, and from a file's header only what places them in
      space: the voxel size, position and orientation. DICOM and NIfTI headers often hold names,
      dates and record numbers; we do not store, log or return any header field, and the images we
      send back are re-encoded without metadata. Still, remove identifiers from DICOM and NIfTI
      headers before you upload, because the file passes through Cloudflare on its way to us.
    </p>
  </PolicySection>

  <PolicySection title="Tracking">
    <p>No accounts, no cookies, no analytics, no trackers, and no third-party scripts or fonts.</p>
  </PolicySection>

  <PolicySection title="Request logs">
    <p>
      To run and protect the site, our servers may log details of each request: the time, the page
      or file asked for, the response status, your IP address, and your browser's user agent. These
      logs never contain the images you upload, their file names, or the results, and they are kept
      for 14 days.
    </p>
    <p>
      Rate limits are enforced on IP addresses, which the reverse proxy holds in memory only
      briefly.
    </p>
  </PolicySection>

  <PolicySection title="Cloudflare">
    <p>
      All traffic to this site, including uploads, passes through Cloudflare on its way to our
      servers. Cloudflare sees each request, including your IP address, and handles it under the
      <a
        class="font-medium text-primary underline underline-offset-2 hover:opacity-80"
        href="https://www.cloudflare.com/privacypolicy/"
      >
        Cloudflare privacy policy</a
      >.
    </p>
  </PolicySection>

  <PolicySection title="Model weights">
    <p>
      Downloads of model weights are handled like any other request: they may be logged as above,
      and nothing else about you is kept.
    </p>
  </PolicySection>

  <PolicySection title="Demo images">
    <p>
      Demo images come from open research datasets, such as MedMNIST. Each dataset's license is
      shown on its model page.
    </p>
  </PolicySection>

  <PolicySection title="Not medical advice">
    <p>
      The models are research software, not a medical device. Do not use the results for any medical
      decision.
    </p>
  </PolicySection>

  <PolicySection title="Contact">
    <p>
      Open an issue at
      <a
        class="font-medium text-primary underline underline-offset-2 hover:opacity-80"
        href="https://github.com/isaiah-harville/opendiagnostics/issues"
      >
        github.com/isaiah-harville/opendiagnostics/issues</a
      >.
    </p>
  </PolicySection>
</article>
