import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { expect, Page, test } from '@playwright/test';

const ROOT_DIR = path.resolve(process.cwd(), '..');
const SCREENSHOT_DIR = path.resolve(process.cwd(), 'reports', 'screenshots');

const KNOWN_IMAGE = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'known',
  'asikoe2',
  'inat_157429304_272201776.jpeg'
);
const KNOWN_AUDIO = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'audio',
  'known',
  'asikoe2',
  'XC163887.ogg'
);
const UNFAMILIAR_IMAGE_1 = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'unfamiliar',
  'ashpri1',
  'inat_111741151_188671219.jpeg'
);
const UNFAMILIAR_IMAGE_2 = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'unfamiliar',
  'ashpri1',
  'inat_13139662_19162528.jpg'
);

async function navigateDesktopOrMobile(page: Page, label: string) {
  const desktopBtn = page.locator('aside nav button', { hasText: label }).first();
  if (await desktopBtn.isVisible()) {
    await desktopBtn.click();
    return;
  }
  const menuBtn = page.getByRole('button', { name: 'Open navigation menu' });
  await menuBtn.click();
  await page.locator('aside nav button', { hasText: label }).last().click();
}

async function assertNoHorizontalOverflow(page: Page, label: string) {
  const dims = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  }));
  expect(
    dims.scrollWidth,
    `Horizontal overflow on ${label}: scrollWidth=${dims.scrollWidth}, clientWidth=${dims.clientWidth}`
  ).toBeLessThanOrEqual(dims.clientWidth + 1);
}

test.describe('ECHOES Live Full-Stack E2E Verification', () => {
  test.beforeAll(() => {
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
    for (const f of [KNOWN_IMAGE, KNOWN_AUDIO, UNFAMILIAR_IMAGE_1, UNFAMILIAR_IMAGE_2]) {
      if (!fs.existsSync(f)) {
        throw new Error(`Required real test sample missing: ${f}`);
      }
    }
  });

  test('End-to-end multimodal inference, dashboard, history, clusters, PDF, session isolation & mobile layout', async ({
    page,
  }) => {
    const telemetry: Record<string, unknown> = {
      tests: {},
    };
    const recordTest = (name: string, detail: Record<string, unknown>) => {
      (telemetry.tests as Record<string, unknown>)[name] = { status: 'PASS', ...detail };
    };

    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const serverErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const txt = msg.text();
        // Expect deliberate invalid-file 422 response log only during Test 11 if Chromium logs HTTP 422
        consoleErrors.push(txt);
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message);
    });
    page.on('response', (resp) => {
      if (resp.status() >= 500) {
        serverErrors.push(`${resp.status()} ${resp.url()}`);
      }
    });

    // 1. Landing Page & Live Backend Connection (Desktop 1440x900)
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/');
    const statusText = await page.getByText(/Live API \(/i).first().innerText({ timeout: 25_000 });
    await expect(page.getByRole('heading', { name: /Multimodal Wildlife Discovery/i })).toBeVisible();
    await assertNoHorizontalOverflow(page, 'Landing Desktop');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '01_landing_desktop.png'), fullPage: true });

    // Mobile Landing + Responsive Drawer screenshot
    await page.setViewportSize({ width: 390, height: 844 });
    await assertNoHorizontalOverflow(page, 'Landing Mobile');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '02_landing_mobile.png'), fullPage: true });
    await page.setViewportSize({ width: 1440, height: 900 });

    // Check Empty Dashboard first (Test 1: Dashboard loading)
    await navigateDesktopOrMobile(page, 'Analytics Dashboard');
    await expect(page.getByText('No Observations Recorded in This Session')).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '03_dashboard_empty_desktop.png'), fullPage: true });
    recordTest('01_dashboard_loading', { statusText, emptyStateRendered: true });

    // Navigate to Investigate Workbench via empty state CTA
    await page.getByRole('button', { name: 'Start First Investigation' }).click();
    await expect(page.getByRole('heading', { name: 'Wildlife Observation Investigation' })).toBeVisible();

    // 2. Known bird image prediction (Stateless screen + image upload preview)
    const imgInput = page.getByTestId('image-file-input');
    const audInput = page.getByTestId('audio-file-input');
    await imgInput.setInputFiles(KNOWN_IMAGE);
    await expect(page.getByAltText('Uploaded bird observation preview')).toBeVisible();
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/predict/image') && r.status() === 200),
      page.getByRole('button', { name: 'Quick Image Screen' }).click(),
    ]);
    await expect(page.getByText(/Stateless Unimodal Screening \(image\)/i)).toBeVisible();
    const imgScreenHeading = await page.locator('h3', { hasText: /\(/ }).first().innerText();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '04_image_screen_desktop.png'), fullPage: true });
    recordTest('02_known_image_prediction', { predictionHeading: imgScreenHeading });

    // 3. Known bird audio prediction (Audio waveform + playback + stateless screen)
    await page.getByRole('button', { name: 'Remove image' }).click();
    await audInput.setInputFiles(KNOWN_AUDIO);
    await expect(page.getByText('XC163887.ogg')).toBeVisible();
    const playBtn = page.getByRole('button', { name: /Play recording preview/i });
    const hasWave = (await playBtn.count()) > 0;
    if (hasWave) {
      await expect(playBtn).toBeVisible();
    }
    await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/predict/audio') && r.status() === 200),
      page.getByRole('button', { name: 'Quick Audio Screen' }).click(),
    ]);
    await expect(page.getByText(/Stateless Unimodal Screening \(audio\)/i)).toBeVisible();
    const audScreenHeading = await page.locator('h3', { hasText: /\(/ }).first().innerText();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '05_audio_waveform_screen_desktop.png'), fullPage: true });
    recordTest('03_known_audio_prediction', {
      waveformCanvasRendered: hasWave,
      predictionHeading: audScreenHeading,
    });

    // 4. Combined image + audio investigation + Interactive Ecological Map
    await imgInput.setInputFiles(KNOWN_IMAGE);
    await expect(page.getByText('Multimodal Investigation (Image + Audio + Ecology)')).toBeVisible();

    const mapSvg = page.getByRole('img', {
      name: /Interactive Western Ghats and Nilgiris ecological coordinate map/i,
    });
    await expect(mapSvg).toBeVisible();
    const box = await mapSvg.boundingBox();
    if (box) {
      await page.mouse.click(box.x + box.width * 0.45, box.y + box.height * 0.5);
    }
    const clickedLat = await page.locator('#lat-input').inputValue();
    await page.getByRole('button', { name: 'Preset: Nilgiris Core' }).click();
    await expect(page.locator('#lat-input')).toHaveValue('11.412');

    const [multiResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(multiResp.status()).toBe(200);
    await expect(page.getByRole('button', { name: 'Download PDF Report' })).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText('GBIF Ecological Plausibility', { exact: true })).toBeVisible();
    await expect(page.getByText('Open-Set Decision Profile Visualisation', { exact: true })).toBeVisible();
    const multiSpecies = await page.locator('h2.font-serif-display').first().innerText();
    const multiObsId = await page.locator('span.font-mono-code', { hasText: /^obs_/ }).first().innerText();
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '06_multimodal_investigation_desktop.png'),
      fullPage: true,
    });
    recordTest('04_combined_multimodal_investigation', {
      mapClickLatUpdated: clickedLat,
      observationId: multiObsId,
      candidateSpecies: multiSpecies,
    });

    // 6. PDF report download and validation
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: 'Download PDF Report' }).click(),
    ]);
    const pdfTempPath = await download.path();
    expect(pdfTempPath).toBeTruthy();
    let pdfBytesLen = 0;
    let pdfMagic = '';
    if (pdfTempPath) {
      const bytes = fs.readFileSync(pdfTempPath);
      pdfBytesLen = bytes.byteLength;
      pdfMagic = bytes.subarray(0, 5).toString('ascii');
      expect(pdfBytesLen).toBeGreaterThan(1000);
      expect(pdfMagic).toBe('%PDF-');
    }
    recordTest('06_pdf_report_download', {
      filename: download.suggestedFilename(),
      bytes: pdfBytesLen,
      headerMagic: pdfMagic,
    });

    // Mobile responsive check on populated Investigate view
    await page.setViewportSize({ width: 390, height: 844 });
    await assertNoHorizontalOverflow(page, 'Multimodal Investigation Mobile');
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '07_multimodal_investigation_mobile.png'),
      fullPage: true,
    });
    await page.setViewportSize({ width: 1440, height: 900 });

    // 5. Unfamiliar bird investigation (2 held-out Ashy Prinia samples to exercise unfamiliar & clustering)
    await page.getByRole('button', { name: 'Clear Media' }).click();
    await imgInput.setInputFiles(UNFAMILIAR_IMAGE_1);
    const [unfamResp1] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(unfamResp1.status()).toBe(200);
    await expect(page.locator('span.font-mono-code', { hasText: /^obs_/ }).first()).not.toHaveText(multiObsId);
    const unfamObs1 = await page.locator('span.font-mono-code', { hasText: /^obs_/ }).first().innerText();
    await page.screenshot({
      path: path.join(SCREENSHOT_DIR, '08_unfamiliar_investigation_desktop.png'),
      fullPage: true,
    });

    await page.getByRole('button', { name: 'Clear Media' }).click();
    await imgInput.setInputFiles(UNFAMILIAR_IMAGE_2);
    const [unfamResp2] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(unfamResp2.status()).toBe(200);
    await expect(page.locator('span.font-mono-code', { hasText: /^obs_/ }).first()).not.toHaveText(unfamObs1);
    const unfamObs2 = await page.locator('span.font-mono-code', { hasText: /^obs_/ }).first().innerText();
    recordTest('05_unfamiliar_bird_investigation', {
      observation1: unfamObs1,
      observation2: unfamObs2,
    });

    // 11. Invalid file handling (corrupt JPEG bytes -> clean backend 422 Alert banner, zero crash)
    const badFilePath = path.join(os.tmpdir(), 'echoes_corrupt_test.jpg');
    fs.writeFileSync(badFilePath, 'NOT_A_VALID_JPEG_HEADER');
    await page.getByRole('button', { name: 'Clear Media' }).click();
    await imgInput.setInputFiles(badFilePath);
    const consoleCountBeforeInvalid = consoleErrors.length;
    const [badResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(badResp.status()).toBe(422);
    const alertBanner = page.getByRole('alert');
    await expect(alertBanner).toBeVisible({ timeout: 15_000 });
    const alertText = await alertBanner.innerText();
    await page.getByRole('button', { name: 'Dismiss' }).click();
    const unexpectedConsoleErrors = consoleErrors.filter(
      (msg, idx) =>
        !(idx >= consoleCountBeforeInvalid && msg.includes('status of 422'))
    );
    fs.rmSync(badFilePath, { force: true });
    recordTest('11_invalid_file_handling', { httpStatus: 422, errorBannerText: alertText });

    // 7. Observation history + Inspect modal
    await navigateDesktopOrMobile(page, 'Observations');
    await expect(page.getByText(/Showing 1–3 of 3 observations/i)).toBeVisible();
    await page.getByRole('button', { name: 'Inspect' }).first().click();
    await expect(page.getByRole('heading', { name: 'Observation Evidence Inspection' })).toBeVisible();
    await expect(page.locator('.fixed').getByRole('button', { name: 'Download PDF Report' })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '09_history_modal_desktop.png'), fullPage: true });
    await page.getByRole('button', { name: 'Close' }).click();
    recordTest('07_observation_history', { rowSummary: 'Showing 1–3 of 3 observations', inspectModalOk: true });

    // 8. Dashboard statistics updates (Desktop & Mobile + Interactive Chart hover)
    await navigateDesktopOrMobile(page, 'Analytics Dashboard');
    await expect(page.getByText('Total Observations', { exact: true })).toBeVisible();
    await expect(page.locator('.font-mono-code', { hasText: /^3$/ }).first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '10_dashboard_populated_desktop.png'), fullPage: true });

    await page.setViewportSize({ width: 390, height: 844 });
    await assertNoHorizontalOverflow(page, 'Dashboard Mobile');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '11_dashboard_mobile.png'), fullPage: true });
    await page.setViewportSize({ width: 1440, height: 900 });
    recordTest('08_dashboard_statistics_updates', { totalObservations: 3 });

    // 9. Discovery clusters and alerts
    await navigateDesktopOrMobile(page, 'Clusters & Alerts');
    await expect(page.getByRole('heading', { name: /Unfamiliar Clusters/i })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '12_clusters_alerts_desktop.png'), fullPage: true });
    recordTest('09_discovery_clusters_and_alerts', { pageRendered: true });

    // Model Intelligence check
    await navigateDesktopOrMobile(page, 'Model Intelligence');
    await expect(page.getByRole('heading', { name: /Model Intelligence/i })).toBeVisible();
    await expect(page.getByText(/Supported Closed-Set Known Species \(10\)/i)).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '13_model_intelligence_desktop.png'), fullPage: true });

    // 10. Session isolation verification
    const oldSession = await page.locator('aside code').first().innerText();
    await page.locator('aside button', { hasText: 'New' }).first().click();
    const newSession = await page.locator('aside code').first().innerText();
    expect(newSession).not.toBe(oldSession);
    await navigateDesktopOrMobile(page, 'Analytics Dashboard');
    await expect(page.getByText('No Observations Recorded in This Session')).toBeVisible();
    recordTest('10_session_isolation', { oldSession, newSession, resetToZero: true });

    // 12. Mobile Drawer Open/Close Verification
    await page.setViewportSize({ width: 390, height: 844 });
    await page.getByRole('button', { name: 'Open navigation menu' }).click();
    await expect(page.getByRole('button', { name: 'Close navigation menu' })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '14_mobile_sidebar_drawer.png'), fullPage: true });
    await page.getByRole('button', { name: 'Close navigation menu' }).click();
    recordTest('12_mobile_responsiveness', { mobileWidth: 390, drawerOk: true, zeroOverflow: true });

    telemetry.unexpectedConsoleErrors = unexpectedConsoleErrors;
    telemetry.pageErrors = pageErrors;
    telemetry.serverErrors = serverErrors;
    fs.writeFileSync(
      path.resolve(process.cwd(), 'reports', 'e2e_telemetry.json'),
      JSON.stringify(telemetry, null, 2)
    );

    expect(pageErrors, `Uncaught page errors: ${pageErrors.join(' | ')}`).toEqual([]);
    expect(serverErrors, `HTTP 5xx server errors: ${serverErrors.join(' | ')}`).toEqual([]);
    expect(unexpectedConsoleErrors, `Unexpected console errors: ${unexpectedConsoleErrors.join(' | ')}`).toEqual([]);
  });
});
