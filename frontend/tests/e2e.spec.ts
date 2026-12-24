import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { expect, Page, test } from '@playwright/test';

const ROOT_DIR = path.resolve(process.cwd(), '..');
const SCREENSHOT_DIR = path.resolve(process.cwd(), 'reports', 'screenshots');

const KNOWN_KOEL_IMAGE = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'known',
  'asikoe2',
  'inat_191148132_335258926.jpeg'
);
const KNOWN_DRONGO_IMAGE = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'known',
  'asikoe2',
  'inat_15161461_22668673.jpeg'
);
const KNOWN_KOEL_AUDIO = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'audio',
  'known',
  'asikoe2',
  'XC179229.ogg'
);
const NOISE_AUDIO = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'audio',
  'known',
  'asikoe2',
  'XC163888.ogg'
);
const UNFAMILIAR_IMAGE_1 = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'unfamiliar',
  'grejun2',
  'inat_248040450_443116277.jpeg'
);
const UNFAMILIAR_IMAGE_2 = path.join(
  ROOT_DIR,
  'datasets',
  'raw',
  'images',
  'unfamiliar',
  'grejun2',
  'inat_325296798_588943865.jpg'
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

async function clearMediaIfVisible(page: Page) {
  const btn = page.getByRole('button', { name: 'Clear Media' });
  if (await btn.isVisible()) {
    await btn.click();
  }
}

test.describe('ECHOES Phase 13D/13E Live Full-Stack Verification', () => {
  test.beforeAll(() => {
    fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
    for (const f of [
      KNOWN_KOEL_IMAGE,
      KNOWN_DRONGO_IMAGE,
      KNOWN_KOEL_AUDIO,
      NOISE_AUDIO,
      UNFAMILIAR_IMAGE_1,
      UNFAMILIAR_IMAGE_2,
    ]) {
      if (!fs.existsSync(f)) {
        throw new Error(`Required real test sample missing: ${f}`);
      }
    }
  });

  test('End-to-end scientific correctness, duplicates, PDF, clustering, responsiveness & session isolation', async ({
    page,
  }) => {
    const telemetry: Record<string, unknown> = { tests: {} };
    const recordTest = (name: string, detail: Record<string, unknown>) => {
      (telemetry.tests as Record<string, unknown>)[name] = { status: 'PASS', ...detail };
    };

    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const serverErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));
    page.on('response', (resp) => {
      if (resp.status() >= 500) serverErrors.push(`${resp.status()} ${resp.url()}`);
    });

    // 1. Landing Page & Live Backend Readiness across Desktop (1366/1920) & Mobile/Tablet (375/768)
    await page.setViewportSize({ width: 1366, height: 850 });
    await page.goto('/');
    const statusText = await page.getByText(/Live API \(/i).first().innerText({ timeout: 30_000 });
    await expect(page.getByRole('heading', { name: /Multimodal Biodiversity Discovery/i })).toBeVisible();
    await expect(page.getByText('57,600').first()).toBeVisible();
    await assertNoHorizontalOverflow(page, 'Landing 1366px');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '01_landing_desktop.png'), fullPage: true });

    for (const vp of [
      { width: 375, height: 812, name: 'Landing 375px' },
      { width: 768, height: 1024, name: 'Landing 768px' },
      { width: 1920, height: 1080, name: 'Landing 1920px' },
    ]) {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await assertNoHorizontalOverflow(page, vp.name);
      if (vp.width === 375) {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, '02_landing_mobile_375.png'), fullPage: true });
      }
    }
    await page.setViewportSize({ width: 1366, height: 850 });

    // Empty Dashboard first
    await navigateDesktopOrMobile(page, 'Analytics Dashboard');
    await expect(page.getByText('No Observations Recorded in This Session')).toBeVisible();
    recordTest('01_startup_readiness_empty_dashboard', { statusText });

    await page.getByRole('button', { name: 'Start First Investigation' }).click();
    await expect(page.getByRole('heading', { name: 'Wildlife Observation Investigation' })).toBeVisible();

    const imgInput = page.getByTestId('image-file-input');
    const audInput = page.getByTestId('audio-file-input');

    // 2. Real KNOWN Species Multimodal Agreement (Asian Koel Image + Asian Koel Audio)
    await imgInput.setInputFiles(KNOWN_KOEL_IMAGE);
    await audInput.setInputFiles(KNOWN_KOEL_AUDIO);
    await expect(page.getByText('Multimodal Investigation (Image + Audio + Ecology)')).toBeVisible();
    const [knownResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(knownResp.status()).toBe(200);
    await expect(page.getByRole('heading', { name: 'Asian Koel' }).first()).toBeVisible();
    await expect(page.getByText('Eudynamys scolopaceus').first()).toBeVisible();
    const knownObsId = await page.locator('span.font-mono-code', { hasText: /^obs_/ }).first().innerText();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '03_known_species_multimodal.png'), fullPage: true });
    recordTest('02_known_species_real_inference', { observationId: knownObsId });

    // 3. Real PDF Report Download
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: 'Download PDF Report' }).click(),
    ]);
    const pdfTempPath = await download.path();
    expect(pdfTempPath).toBeTruthy();
    if (pdfTempPath) {
      const bytes = fs.readFileSync(pdfTempPath);
      expect(bytes.byteLength).toBeGreaterThan(1000);
      expect(bytes.subarray(0, 5).toString('ascii')).toBe('%PDF-');
    }
    recordTest('03_pdf_download', { filename: download.suggestedFilename() });

    // 4. Real POTENTIALLY_UNFAMILIAR Species Investigation + Duplicate Detection Warning
    await clearMediaIfVisible(page);
    await imgInput.setInputFiles(UNFAMILIAR_IMAGE_1);
    const [unfamResp1] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(unfamResp1.status()).toBe(200);
    await expect(page.getByRole('heading', { name: 'Potentially Unfamiliar Species' }).first()).toBeVisible();
    await expect(page.getByText(/Specialist verification is required/i).first()).toBeVisible();
    await expect(page.getByText('Novelty Score').first()).toBeVisible();
    const unfamObs1 = await page.locator('span.font-mono-code', { hasText: /^obs_/ }).first().innerText();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '04_unfamiliar_species_result.png'), fullPage: true });

    // Re-upload EXACT same unfamiliar image -> MUST warn "Duplicate evidence detected" without inflating records
    await page.getByRole('button', { name: 'Run Full Investigation' }).click();
    await expect(page.getByText('Duplicate evidence detected').first()).toBeVisible({ timeout: 15_000 });
    await expect(page.getByRole('button', { name: 'View Previous Investigation' }).first()).toBeVisible();
    await expect(page.getByRole('button', { name: 'Download Existing Report' }).first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '05_duplicate_evidence_warning.png'), fullPage: true });
    await page.getByRole('button', { name: 'Cancel' }).click();
    recordTest('04_unfamiliar_and_duplicate_warning', { unfamiliarId: unfamObs1 });

    // Confirm duplicate did NOT create a fake recurring cluster on Clusters & Alerts!
    await navigateDesktopOrMobile(page, 'Clusters & Alerts');
    await expect(page.getByText('Singleton (1 observation)').first()).toBeVisible();

    // Now upload a SECOND GENUINELY DIFFERENT unfamiliar specimen -> MUST become a true Recurring Pattern (2)!
    await navigateDesktopOrMobile(page, 'Investigate');
    await clearMediaIfVisible(page);
    await imgInput.setInputFiles(UNFAMILIAR_IMAGE_2);
    const [unfamResp2] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(unfamResp2.status()).toBe(200);
    await navigateDesktopOrMobile(page, 'Clusters & Alerts');
    await expect(page.getByText('Recurring Pattern (2)').first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '06_recurring_cluster_integrity.png'), fullPage: true });
    recordTest('05_recurring_cluster_integrity', { recurringClusterVerified: true });

    // 5. Real NOISE Audio Investigation
    await navigateDesktopOrMobile(page, 'Investigate');
    await clearMediaIfVisible(page);
    await audInput.setInputFiles(NOISE_AUDIO);
    const [noiseResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(noiseResp.status()).toBe(200);
    await expect(page.getByRole('heading', { name: 'Environmental Noise Detected' })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '07_noise_result.png'), fullPage: true });
    recordTest('06_noise_real_inference', { verified: true });

    // 6. Real Conflicting Multimodal Evidence (Black Drongo Image + Asian Koel Audio)
    await clearMediaIfVisible(page);
    await imgInput.setInputFiles(KNOWN_DRONGO_IMAGE);
    await audInput.setInputFiles(KNOWN_KOEL_AUDIO);
    const [conflictResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(conflictResp.status()).toBe(200);
    await expect(page.getByRole('heading', { name: 'Conflicting Wildlife Evidence' }).first()).toBeVisible();
    await expect(page.getByText('Visual Candidate', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('Acoustic Candidate', { exact: true }).first()).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '08_conflicting_multimodal.png'), fullPage: true });
    recordTest('07_conflicting_multimodal_real_inference', { verified: true });

    // 7. Invalid file validation error (422)
    const badFilePath = path.join(os.tmpdir(), 'echoes_corrupt_test.jpg');
    fs.writeFileSync(badFilePath, 'NOT_A_VALID_JPEG_HEADER');
    await clearMediaIfVisible(page);
    await imgInput.setInputFiles(badFilePath);
    const consoleCountBeforeInvalid = consoleErrors.length;
    const [badResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes('/api/investigate') && r.request().method() === 'POST'),
      page.getByRole('button', { name: 'Run Full Investigation' }).click(),
    ]);
    expect(badResp.status()).toBe(422);
    await expect(page.getByRole('alert')).toBeVisible({ timeout: 15_000 });
    await page.getByRole('button', { name: 'Dismiss' }).click();
    const unexpectedConsoleErrors = consoleErrors.filter(
      (msg, idx) => !(idx >= consoleCountBeforeInvalid && msg.includes('status of 422'))
    );
    fs.rmSync(badFilePath, { force: true });

    // 8. Observations History & Modal Inspection (5 independent observations)
    await navigateDesktopOrMobile(page, 'Observations');
    await expect(page.getByText(/Showing 1–5 of 5 observations/i)).toBeVisible();
    await expect(page.getByText('Environmental Noise Detected').first()).toBeVisible();
    await page.getByRole('button', { name: 'Inspect' }).first().click();
    await expect(page.getByRole('heading', { name: 'Observation Evidence Inspection' })).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '09_history_modal.png'), fullPage: true });
    await page.getByRole('button', { name: 'Close' }).click();
    recordTest('08_history_retrieval', { totalIndependent: 5 });

    // 9. Dashboard Scientific Correctness (strict KNOWN distribution + separated KPIs)
    await navigateDesktopOrMobile(page, 'Analytics Dashboard');
    await expect(page.getByText('Known Species Distribution')).toBeVisible();
    await expect(page.getByText('Unfamiliar Evidence (Closest Known Reference)')).toBeVisible();
    await expect(page.getByText('Investigation Priorities')).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '10_dashboard_scientific_stats.png'), fullPage: true });

    for (const vp of [
      { width: 375, height: 812, name: 'Dashboard 375px' },
      { width: 768, height: 1024, name: 'Dashboard 768px' },
      { width: 1920, height: 1080, name: 'Dashboard 1920px' },
    ]) {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await assertNoHorizontalOverflow(page, vp.name);
    }
    await page.setViewportSize({ width: 1366, height: 850 });
    recordTest('09_dashboard_and_responsive_layouts', { verified: true });

    // 9b. Model Intelligence & Adaption AI Evaluation Dashboard
    await navigateDesktopOrMobile(page, 'Model Intelligence');
    await expect(
      page.getByText('Adaption AI AutoScientist Model & Evaluation Intelligence').first()
    ).toBeVisible();
    await expect(page.getByText('B. Curated Dataset Transformation Pipeline').first()).toBeVisible();
    await assertNoHorizontalOverflow(page, 'Model Intelligence Desktop');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '12_model_intelligence_adaption.png'), fullPage: true });

    // 10. Session Isolation Check
    const oldSession = await page.locator('aside code').first().innerText();
    await page.locator('aside button', { hasText: 'New' }).first().click();
    const newSession = await page.locator('aside code').first().innerText();
    expect(newSession).not.toBe(oldSession);
    await navigateDesktopOrMobile(page, 'Analytics Dashboard');
    await expect(page.getByText('No Observations Recorded in This Session')).toBeVisible();
    recordTest('10_session_isolation', { oldSession, newSession });

    telemetry.unexpectedConsoleErrors = unexpectedConsoleErrors;
    telemetry.pageErrors = pageErrors;
    telemetry.serverErrors = serverErrors;
    fs.writeFileSync(
      path.resolve(process.cwd(), 'reports', 'e2e_telemetry.json'),
      JSON.stringify(telemetry, null, 2)
    );

    expect(pageErrors).toEqual([]);
    expect(serverErrors).toEqual([]);
    expect(unexpectedConsoleErrors).toEqual([]);
  });

  test('Cold-start connection failure recovery preserves uploaded evidence files (fixture route simulation)', async ({
    page,
  }) => {
    const netLog: string[] = [];
    page.on('requestfailed', (req) => netLog.push(`FAIL ${req.url()} :: ${req.failure()?.errorText}`));
    page.on('response', (res) => {
      if (res.url().includes('/api/')) netLog.push(`${res.status()} ${res.url()}`);
    });
    await page.route('**/api/health', async (route) => {
      await route.fulfill({
        status: 503,
        headers: { 'Access-Control-Allow-Origin': '*' },
        contentType: 'application/json',
        body: '{"detail":"Service starting"}',
      });
    });

    await page.goto('/');
    await expect(page.getByText('Preparing the wildlife analysis engine')).toBeVisible({ timeout: 15_000 });
    await page.getByRole('button', { name: 'Investigate', exact: true }).first().click();

    // User selects a photograph BEFORE backend finishes waking up
    await page.getByTestId('image-file-input').setInputFiles(KNOWN_KOEL_IMAGE);
    await expect(page.getByAltText('Uploaded bird observation preview')).toBeVisible();

    // Unroute simulated cold-start failure so live backend responds, then trigger Retry Connection
    await page.unroute('**/api/health');
    await page.getByRole('button', { name: 'Retry Connection' }).click();
    try {
      await expect(page.getByText(/Live API \(/i).first()).toBeVisible({ timeout: 25_000 });
    } catch (e) {
      throw new Error(`${e instanceof Error ? e.message : String(e)} | NET_LOG=${JSON.stringify(netLog)}`);
    }

    // Selected file MUST remain preserved after connection recovery
    await expect(page.getByAltText('Uploaded bird observation preview')).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '11_cold_start_recovery_preserved_file.png'), fullPage: true });
  });

  test('Ghost Population bonus challenge dashboard, filters, PDF export & mobile layout', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    await page.setViewportSize({ width: 1366, height: 850 });
    await page.goto('/');
    await expect(page.getByText(/Live API \(/i).first()).toBeVisible({ timeout: 30_000 });

    // Discoverable directly from Landing Page via Explore Ghost Population
    await page.getByRole('button', { name: 'Explore Ghost Population' }).click();
    await expect(page.getByRole('heading', { name: 'Ghost Population' })).toBeVisible();
    await expect(page.getByText('Ooty Hacks 2026 — Bonus Challenge')).toBeVisible();
    await expect(page.getByText('89.17%').first()).toBeVisible();
    await expect(page.getByText('30/30').first()).toBeVisible();

    // Interactive filters
    await page.getByRole('button', { name: 'BLIND (Blind 60)' }).click();
    await expect(page.getByText('BLIND partition values are unevaluated model estimates', { exact: false })).toBeVisible();
    await page.getByRole('button', { name: 'CENTRAL', exact: true }).click();
    await page.getByRole('button', { name: 'CAL (Labelled 60)' }).click();
    await page.getByRole('button', { name: 'NORTH', exact: true }).click();

    await page.locator('select[aria-label="Species region filter"]').selectOption('CENTRAL');
    await expect(page.getByText('SP01').first()).toBeVisible();
    await expect(page.getByText('Constraints Satisfied (20 Sites, 30/30 Units)')).toBeVisible();

    // Verify Ghost PDF download
    const [dl] = await Promise.all([
      page.waitForEvent('download'),
      page.getByRole('button', { name: 'Download Scientific PDF Report' }).click(),
    ]);
    expect(dl.suggestedFilename()).toContain('ghost_population');

    await assertNoHorizontalOverflow(page, 'Ghost Population Desktop');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '13_ghost_population_dashboard.png'), fullPage: true });

    await page.setViewportSize({ width: 375, height: 812 });
    await assertNoHorizontalOverflow(page, 'Ghost Population Mobile 375px');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '14_ghost_population_mobile_375.png'), fullPage: true });

    // Dedicated Adaption AI & Species Explorer views + multi-viewport checks
    await page.setViewportSize({ width: 1024, height: 768 });
    await navigateDesktopOrMobile(page, 'Adaption AI');
    await expect(page.getByRole('heading', { name: 'Adaption AI AutoScientist Intelligence' })).toBeVisible();
    await assertNoHorizontalOverflow(page, 'Adaption AI 1024px');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '15_adaption_ai_page.png'), fullPage: true });

    await page.setViewportSize({ width: 1920, height: 1080 });
    await navigateDesktopOrMobile(page, 'Species Explorer');
    await expect(page.getByRole('heading', { name: 'Wildlife Species Explorer' })).toBeVisible();
    await expect(page.getByText('White-throated Kingfisher').first()).toBeVisible();
    await assertNoHorizontalOverflow(page, 'Species Explorer 1920px');
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '16_species_explorer_page.png'), fullPage: true });

    await page.setViewportSize({ width: 1366, height: 850 });
    await navigateDesktopOrMobile(page, 'Investigate');
    await expect(page.getByText('Step 1: Upload Evidence')).toBeVisible();
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, '17_investigate_workbench.png'), fullPage: true });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
