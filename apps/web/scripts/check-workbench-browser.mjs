import AxeBuilder from "@axe-core/playwright";
import { access } from "node:fs/promises";
import { spawn } from "node:child_process";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const webDirectory = fileURLToPath(new URL("../", import.meta.url));
const viteExecutable = fileURLToPath(new URL("../../../node_modules/vite/bin/vite.js", import.meta.url));
const port = Number.parseInt(process.env.ALTER_BROWSER_PORT ?? "4174", 10);
const workbenchUrl = process.env.ALTER_WORKBENCH_URL ?? "http://127.0.0.1:" + port + "/alter-ai/workbench";
const siteBaseUrl = (process.env.ALTER_SITE_BASE_URL ?? workbenchUrl.replace(/\/workbench\/?$/, "")).replace(/\/+$/, "");
const routes = [
  { name: "Landing", url: siteBaseUrl + "/", rootSelector: ".landing-page", heading: /Test an intervention/ },
  { name: "Workbench", url: workbenchUrl, rootSelector: ".workbench-shell", heading: "Inspect a local model" },
];
const widths = [320, 375, 768, 1024, 1280, 1920];
const managedServer = !process.env.ALTER_WORKBENCH_URL && !process.env.ALTER_SITE_BASE_URL;
let server;
let browser;
let serverOutput = "";

async function waitForWorkbench(url) {
  for (let attempt = 0; attempt < 80; attempt += 1) {
    if (server?.exitCode !== null && server?.exitCode !== undefined) {
      throw new Error(`Vite preview exited early (${server.exitCode}). ${serverOutput}`);
    }
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch {
      // Vite has not started listening yet.
    }
    await delay(250);
  }
  throw new Error(`Workbench did not become available at ${url}. ${serverOutput}`);
}

async function checkViewport(page, route, width, scheme, origin) {
  await page.setViewportSize({ width, height: 900 });
  await page.emulateMedia({ colorScheme: scheme });
  const layout = await page.evaluate((rootSelector) => {
    const viewportWidth = document.documentElement.clientWidth;
    const controls = [...document.querySelectorAll(rootSelector + " button, " + rootSelector + " summary, " + rootSelector + " a, " + rootSelector + " code")];
    const clipped = controls.filter((control) => {
      const style = getComputedStyle(control);
      const bounds = control.getBoundingClientRect();
      return style.display !== "none" && style.visibility !== "hidden"
        && bounds.width > 0 && (bounds.left < 0 || bounds.right > viewportWidth + 1);
    }).map((control) => control.textContent?.trim() || control.getAttribute("aria-label") || control.tagName);
    const root = document.querySelector(rootSelector);
    return {
      scrollWidth: document.documentElement.scrollWidth,
      viewportWidth,
      clipped,
      background: root ? getComputedStyle(root).backgroundColor : null,
    };
  }, route.rootSelector);
  if (layout.scrollWidth > layout.viewportWidth + 1) throw new Error(route.name + " " + scheme + " " + width + "px: document scrolls horizontally (" + layout.scrollWidth + "px).");
  if (layout.clipped.length > 0) throw new Error(route.name + " " + scheme + " " + width + "px: controls cross the viewport edge: " + layout.clipped.join(", ") + ".");
  const axe = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze();
  if (axe.violations.length > 0) {
    const summary = axe.violations.map((violation) => `${violation.id}: ${violation.nodes.map((node) => node.target.join(" ")).join(", ")}`).join("; ");
    throw new Error(route.name + " " + scheme + " " + width + "px: axe violations: " + summary);
  }
  const pageOrigin = new URL(route.url).origin;
  if (origin !== pageOrigin) throw new Error("Internal test origin did not match the workbench origin.");
  return layout.background;
}

try {
  await access(new URL("../dist/workbench/index.html", import.meta.url));
  if (managedServer) {
    server = spawn(process.execPath, [viteExecutable, "preview", "--host", "127.0.0.1", "--port", String(port), "--strictPort"], {
      cwd: webDirectory,
      stdio: ["ignore", "pipe", "pipe"],
    });
    server.stdout.on("data", (chunk) => { serverOutput += chunk.toString(); });
    server.stderr.on("data", (chunk) => { serverOutput += chunk.toString(); });
  }
  await waitForWorkbench(workbenchUrl);
  browser = await chromium.launch({
    headless: true,
    ...(process.env.ALTER_BROWSER_CHANNEL ? { channel: process.env.ALTER_BROWSER_CHANNEL } : {}),
  });

  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, colorScheme: "light" });
  const page = await context.newPage();
  const errors = [];
  const externalRequests = [];
  const origin = new URL(workbenchUrl).origin;
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    if (new URL(request.url()).origin !== origin) externalRequests.push(request.url());
  });
  let darkSupported = false;
  for (const route of routes) {
    await page.goto(route.url, { waitUntil: "networkidle" });
    await page.getByRole("heading", { name: route.heading }).waitFor();
    if (route.name === "Workbench") {
      await page.locator(".rail-resource details > summary").click();
      for (const limit of ["Combined selected files", "3,000,000,000 bytes (3 GB)", "32.0 MiB", "512.0 MiB", "1.00 GiB", "Alter-owned WebGPU buffer allocations"]) {
        await page.getByText(limit, { exact: false }).waitFor({ state: "visible" });
      }
    }
    await page.emulateMedia({ colorScheme: "light" });
    const lightBackground = await page.locator(route.rootSelector).evaluate((element) => getComputedStyle(element).backgroundColor);
    await page.emulateMedia({ colorScheme: "dark" });
    const darkBackground = await page.locator(route.rootSelector).evaluate((element) => getComputedStyle(element).backgroundColor);
    if (lightBackground !== darkBackground) darkSupported = true;
  }
  const schemes = darkSupported ? ["light", "dark"] : ["light"];
  for (const route of routes) {
    await page.goto(route.url, { waitUntil: "networkidle" });
    await page.getByRole("heading", { name: route.heading }).waitFor();
    if (route.name === "Workbench") await page.locator(".rail-resource details > summary").click();
    for (const scheme of schemes) {
      for (const width of widths) {
        await checkViewport(page, route, width, scheme, origin);
      }
    }
  }

  await page.goto(workbenchUrl, { waitUntil: "networkidle" });
  const fileInput = page.getByLabel("Select Safetensors model files, optional config.json and model.safetensors.index.json, and optional tokenizer.json");
  const visuallyHidden = await fileInput.evaluate((element) => {
    const style = getComputedStyle(element);
    return style.position === "absolute" && style.clipPath === "inset(50%)" && element.getBoundingClientRect().width <= 1;
  });
  if (!visuallyHidden) throw new Error("The native model file input is not using the visually hidden pattern.");
  if (!await page.getByRole("button", { name: /Try bundled dense fixture/ }).isVisible()) {
    throw new Error("The bundled fixture action is not visible in the empty Workbench.");
  }

  await page.setViewportSize({ width: 375, height: 900 });
  const syntheticFixtureButton = page.getByRole("button", { name: "Try bundled synthetic fixture", exact: true });
  await syntheticFixtureButton.click();
  await page.locator(".weight-report .weight-table-scroll").waitFor({ state: "visible", timeout: 10_000 });
  const fixtureLayout = await page.evaluate(() => {
    const viewportWidth = document.documentElement.clientWidth;
    const tableScroll = document.querySelector(".weight-report .weight-table-scroll");
    const table = tableScroll?.querySelector(".weight-table");
    if (!tableScroll || !table) return { error: "Synthetic fixture did not render its tensor table." };
    const scrollRect = tableScroll.getBoundingClientRect();
    const sortButtons = [...table.querySelectorAll("thead button")];
    const sortButtonsReachable = sortButtons.length > 0 && sortButtons.every((button) => {
      const bounds = button.getBoundingClientRect();
      return bounds.left >= scrollRect.left - 1 && bounds.right <= scrollRect.right + 1;
    });
    tableScroll.scrollLeft = tableScroll.scrollWidth;
    const lastHeader = table.querySelector("thead th:last-child");
    const lastHeaderRect = lastHeader?.getBoundingClientRect();
    const clipped = [...document.querySelectorAll(".workbench-shell button, .workbench-shell summary, .workbench-shell a, .workbench-shell input, .workbench-shell select, .workbench-shell textarea, .workbench-shell [role=button]")]
      .filter((control) => !control.closest(".weight-table-scroll"))
      .filter((control) => {
        const style = getComputedStyle(control);
        const bounds = control.getBoundingClientRect();
        return style.display !== "none" && style.visibility !== "hidden"
          && bounds.width > 0 && (bounds.left < 0 || bounds.right > viewportWidth + 1);
      })
      .map((control) => control.textContent?.trim() || control.getAttribute("aria-label") || control.tagName);
    return {
      scrollWidth: document.documentElement.scrollWidth,
      viewportWidth,
      clipped,
      tableScrollLeft: tableScroll.scrollLeft,
      tableScrollWidth: tableScroll.scrollWidth,
      tableClientWidth: tableScroll.clientWidth,
      tableOverflowX: getComputedStyle(tableScroll).overflowX,
      tableWithinViewport: scrollRect.left >= -1 && scrollRect.right <= viewportWidth + 1,
      sortButtonsReachable,
      lastColumnReachable: Boolean(lastHeaderRect && lastHeaderRect.right <= scrollRect.right + 1 && lastHeaderRect.left >= scrollRect.left - 1),
    };
  });
  if (fixtureLayout.error) throw new Error(fixtureLayout.error);
  if (fixtureLayout.scrollWidth > fixtureLayout.viewportWidth + 1) {
    throw new Error(`375px Workbench with synthetic fixture scrolls horizontally (${fixtureLayout.scrollWidth}px).`);
  }
  if (fixtureLayout.clipped.length > 0) throw new Error(`375px Workbench with synthetic fixture has clipped controls: ${fixtureLayout.clipped.join(", ")}.`);
  if (!fixtureLayout.tableWithinViewport || fixtureLayout.tableOverflowX !== "auto" || fixtureLayout.tableScrollWidth <= fixtureLayout.tableClientWidth || !fixtureLayout.sortButtonsReachable || !fixtureLayout.lastColumnReachable) {
    throw new Error("375px Workbench tensor table is not bounded by a usable horizontal scroll region.");
  }
  const fixtureAxe = await new AxeBuilder({ page }).include(".weight-report .weight-table-scroll").withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze();
  if (fixtureAxe.violations.length > 0) {
    const summary = fixtureAxe.violations.map((violation) => `${violation.id}: ${violation.nodes.map((node) => node.target.join(" ")).join(", ")}`).join("; ");
    throw new Error(`375px Workbench tensor table has axe violations: ${summary}.`);
  }
  console.log(`PASS: loaded synthetic fixture at ${fixtureLayout.viewportWidth}px; document width ${fixtureLayout.scrollWidth}px; tensor table scrolls inside the viewport and exposes its sort controls and final column.`);

  let benchmarkStatus = "skipped";
  let availability = "not probed";
  if (process.env.ALTER_SKIP_RUNTIME_PROBE !== "1") {
    await page.setViewportSize({ width: 1280, height: 900 });
    await page.getByRole("button", { name: "Enable browser testing" }).click();
    await page.locator(".runtime-panel").getByText("Adapter probe time").waitFor({ timeout: 6_000 });
    const sourceTagged = await page.locator(".runtime-panel .runtime-source").count();
    if (sourceTagged < 3) throw new Error("The runtime report did not render source tags for device values.");
    await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]).analyze().then((result) => {
      if (result.violations.length > 0) throw new Error(`Runtime report introduced ${result.violations.length} axe violation(s).`);
    });
    const runtimeSummary = await page.locator(".runtime-panel .runtime-metrics").innerText();
    const benchmarkSummary = await page.locator(".runtime-panel .runtime-benchmark").innerText();
    availability = runtimeSummary.includes("Available") ? "available" : runtimeSummary.includes("Unavailable") ? "unavailable" : "unknown";
    const lowerBenchmarkSummary = benchmarkSummary.toLowerCase();
    benchmarkStatus = lowerBenchmarkSummary.startsWith("fixed webgpu benchmark timed_out") || lowerBenchmarkSummary.startsWith("fixed webgpu benchmark unavailable")
      ? "unavailable"
      : lowerBenchmarkSummary.includes("cached for this browser session")
        ? "cached"
        : lowerBenchmarkSummary.includes("measured in this browser session")
          ? "measured"
          : "unknown";
    if (benchmarkStatus !== "unavailable" && (!benchmarkSummary.includes("GFLOP/s") || !benchmarkSummary.includes("tokens/s"))) {
      throw new Error("The completed benchmark did not show both matmul GFLOP/s and prefill tokens/s.");
    }
  }
  if (errors.length > 0) throw new Error(`Page errors: ${errors.join("; ")}`);
  if (externalRequests.length > 0) throw new Error(`Unexpected external requests: ${externalRequests.join(", ")}`);
  const caseCount = routes.length * widths.length * schemes.length;
  console.log("PASS: " + routes.length + " routes (" + routes.map((route) => route.name).join(", ") + "), " + caseCount + " route/viewport/scheme cases at " + widths.join(", ") + "px in " + schemes.join(" and ") + " mode; axe WCAG 2.0/2.1 A/AA passed with no horizontal overflow, clipped controls, page errors, or external requests. Native file input is visually hidden and the bundled fixture action is present. Runtime source tags " + (benchmarkStatus === "skipped" ? "were not probed" : "rendered; browser reports WebGPU " + availability + "; fixed matmul/prefill probe " + benchmarkStatus) + ". Browser " + browser.version() + ". " + (schemes.includes("dark") ? "Dark scheme is supported." : "Dark mode is not implemented by the current Workbench styles."));
} finally {
  await browser?.close();
  if (server && !server.killed) server.kill("SIGTERM");
}
