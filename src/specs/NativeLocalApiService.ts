import type {TurboModule} from 'react-native';
import {Platform, TurboModuleRegistry} from 'react-native';

export interface Spec extends TurboModule {
  start(port: number): Promise<void>;
  stop(): void;
}

const NativeLocalApiService: Spec | null =
  Platform.OS === 'android'
    ? (TurboModuleRegistry.get<Spec>('LocalApiServiceModule') ?? null)
    : null;

export default NativeLocalApiService;
