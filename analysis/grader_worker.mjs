// Worker thread for grader_validation.mjs: loads the production grader of the v3 client and answers comparison
// requests, like the Web Worker that grades answers in the browser.
import { parentPort, workerData } from 'node:worker_threads';

const { compareLatex } = await import(workerData.url);
parentPort.on('message', async ({ id, answer, solution }) => {
  try {
    const r = await compareLatex(answer, solution);
    parentPort.postMessage({ id, status: r.status, isCorrect: r.isCorrect });
  } catch {
    parentPort.postMessage({ id, status: 'indeterminate', isCorrect: false });
  }
});
parentPort.postMessage({ ready: true });
