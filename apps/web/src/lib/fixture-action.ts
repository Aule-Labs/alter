export async function runFixtureIfAvailable<T extends { available: boolean }>(
  checkCapabilities: () => Promise<T | null>,
  runFixture: (capabilities: T) => Promise<void>,
): Promise<boolean> {
  const capabilities = await checkCapabilities();
  if (!capabilities?.available) return false;
  await runFixture(capabilities);
  return true;
}
