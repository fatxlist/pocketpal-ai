import NativeLocalApiService from '../../specs/NativeLocalApiService';

/**
 * Asks Android to keep PocketPal in the foreground scheduling group while the
 * Local API server is running so backgrounded requests stay on performance cores.
 */
export async function holdLocalApiService(port: number): Promise<void> {
  if (!NativeLocalApiService) {
    return;
  }
  try {
    await NativeLocalApiService.start(port);
  } catch (err) {
    console.warn('[localApiServer] foreground service start failed:', err);
  }
}

export function releaseLocalApiService(): void {
  try {
    NativeLocalApiService?.stop();
  } catch (err) {
    console.warn('[localApiServer] foreground service stop failed:', err);
  }
}
