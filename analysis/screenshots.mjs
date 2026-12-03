// Captures the figures of the paper from a locally running Heat Quiz (frontend on :7280).
// Usage: node screenshots.mjs <out_dir> [name ...]
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';

const require = createRequire('C:/HQ-API-v3.0/frontend/package.json');
const { chromium } = require('playwright');

const BASE = 'https://localhost:7280';
const out = process.argv[2];
const only = new Set(process.argv.slice(3));
fs.mkdirSync(out, { recursive: true });

const shots = [
  { name: 'kb-question', url: '/practice/question/25', focus: 'math-field' },
  { name: 'bs-profile-21', url: '/practice/question/21' },
  { name: 'bs-profile-719', url: '/practice/question/719' },
  { name: 'mc-718', url: '/practice/question/718' },
  { name: 'mc-23', url: '/practice/question/23' },
  { name: 'mc-666', url: '/practice/question/666' },
  { name: 'eb-test', url: '/practice/question/26' },
  { name: 'series-cover', url: '/series/80/play' },
  { name: 'learning-path-convection', url: '/learning-path/29' },
  { name: 'learning-path-viewfactors', url: '/learning-path/7' },
  { name: 'learning-path-radiation-de', url: '/learning-path/4' },
  { name: 'academy-home', url: '/academy' },
  { name: 'academy-section', url: '/academy/rad/rad-surface-brightness' },
  { name: 'academy-present', url: '/academy/rad/rad-surface-brightness/present' },
  { name: 'arcade', url: '/arcade' },
  {
    name: 'kb-equivalent', url: '/practice/question/25',
    actions: async (page) => {
      await page.evaluate(() => {
        const mf = document.querySelector('math-field');
        mf.focus();
        mf.value = '\\frac{a}{4}\\cdot\\frac{\\alpha}{\\lambda_{s}}';
        mf.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await page.waitForTimeout(800);
      await page.getByRole('button', { name: /check answer|submit answer/i }).first().click();
      await page.waitForTimeout(3000);
    },
  },
  {
    name: 'kb-wrong', url: '/practice/question/25',
    actions: async (page) => {
      await page.evaluate(() => {
        const mf = document.querySelector('math-field');
        mf.focus();
        mf.value = '\\frac{\\alpha\\cdot a}{4\\cdot\\lambda_{f}}';
        mf.dispatchEvent(new Event('input', { bubbles: true }));
      });
      await page.waitForTimeout(800);
      await page.getByRole('button', { name: /check answer|submit answer/i }).first().click();
      await page.waitForTimeout(3000);
    },
  },
  {
    name: 'mc-feedback', url: '/practice/question/666',
    actions: async (page) => {
      await page.keyboard.press('e');
      await page.waitForTimeout(400);
      await page.getByRole('button', { name: /submit answer/i }).click();
      await page.waitForTimeout(1500);
    },
  },
  {
    name: 'mc-feedback-wrong', url: '/practice/question/666',
    actions: async (page) => {
      await page.keyboard.press('d');
      await page.waitForTimeout(400);
      await page.getByRole('button', { name: /submit answer/i }).click();
      await page.waitForTimeout(1500);
    },
  },
  {
    name: 'series-page', url: '/series/80/play',
    actions: async (page) => {
      await page.getByText('Practice', { exact: true }).first().click();
      await page.waitForTimeout(300);
      await page.getByRole('button', { name: /begin/i }).click();
      await page.waitForTimeout(2500);
    },
  },
  {
    name: 'bs-open', url: '/practice/question/21',
    actions: async (page) => {
      await page.getByText('Choose the image').first().click();
      await page.waitForTimeout(1500);
    },
  },
];

const browser = await chromium.launch();
const context = await browser.newContext({
  ignoreHTTPSErrors: true,
  viewport: { width: 1280, height: 900 },
  deviceScaleFactor: 2,
  locale: 'en-GB',
});
await context.addInitScript(() => {
  try { localStorage.setItem('hq_preferred_language', 'en'); } catch { /* ignore */ }
});
// Never write practice attempts into the local database while capturing figures.
await context.route(/\/api\/(statistics|student)\//, (route) =>
  route.request().method() === 'GET' ? route.continue() : route.fulfill({ status: 202, body: '' }));
const page = await context.newPage();
for (const s of shots) {
  if (only.size && !only.has(s.name)) continue;
  try {
    await page.goto(BASE + s.url, { waitUntil: 'networkidle', timeout: 60000 });
    await page.waitForTimeout(2500);
    if (s.actions) await s.actions(page);
    if (s.focus) {
      const el = page.locator(s.focus).first();
      if (await el.count()) { await el.click(); await page.waitForTimeout(1200); }
    }
    const file = path.join(out, `${s.name}.png`);
    await page.screenshot({ path: file, fullPage: false });
    console.log('ok', s.name);
  } catch (e) {
    console.log('fail', s.name, String(e).split('\n')[0]);
  }
}
await browser.close();
