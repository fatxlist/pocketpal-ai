package com.pocketpal.localapi

import android.content.Intent
import androidx.core.content.ContextCompat
import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.UiThreadUtil
import com.facebook.react.module.annotations.ReactModule
import com.pocketpal.specs.NativeLocalApiServiceSpec

@ReactModule(name = NativeLocalApiServiceSpec.NAME)
class LocalApiServiceModule(reactContext: ReactApplicationContext) :
    NativeLocalApiServiceSpec(reactContext) {

    override fun start(port: Double, promise: Promise) {
        val react = reactApplicationContext
        UiThreadUtil.runOnUiThread {
            try {
                val intent = Intent(react, LocalApiServerService::class.java)
                    .putExtra(LocalApiServerService.EXTRA_PORT, port.toInt())
                ContextCompat.startForegroundService(react, intent)
                promise.resolve(null)
            } catch (e: Exception) {
                promise.reject(START_FAILED, e.message, e)
            }
        }
    }

    override fun stop() {
        val react = reactApplicationContext
        UiThreadUtil.runOnUiThread {
            try {
                react.stopService(Intent(react, LocalApiServerService::class.java))
            } catch (_: Exception) {
            }
        }
    }

    override fun invalidate() {
        val react = reactApplicationContext
        UiThreadUtil.runOnUiThread {
            try {
                react.stopService(Intent(react, LocalApiServerService::class.java))
            } catch (_: Exception) {
            }
        }
        super.invalidate()
    }

    companion object {
        private const val START_FAILED = "local_api_service_start_failed"
    }
}
