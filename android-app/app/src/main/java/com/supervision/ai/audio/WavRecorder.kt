package com.supervision.ai.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.ByteArrayOutputStream

/**
 * Records microphone audio to a 16 kHz mono PCM16 WAV file for the local ASR endpoint.
 * Audio is captured only while the user holds the recording active (max 30 s) and is
 * sent exclusively to the configured local PC server.
 */
class WavRecorder(
    private val sampleRate: Int = 16_000,
    private val maxDurationS: Int = 30,
) {
    private var recorder: AudioRecord? = null
    private var worker: Thread? = null
    @Volatile private var running = false
    private val pcm = ByteArrayOutputStream()

    fun isRecording(): Boolean = running

    @SuppressLint("MissingPermission")
    fun start() {
        if (running) return
        val minBuffer = AudioRecord.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        if (minBuffer <= 0) {
            throw IllegalStateException("Microphone input is unavailable on this device.")
        }
        val format = AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(sampleRate)
            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
            .build()
        val bufferBytes = maxOf(minBuffer * 2, 6_400)
        val record = AudioRecord.Builder()
            .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
            .setAudioFormat(format)
            .setBufferSizeInBytes(bufferBytes)
            .build()
        if (record.state != AudioRecord.STATE_INITIALIZED) {
            record.release()
            throw IllegalStateException("Microphone could not be initialized.")
        }
        pcm.reset()
        recorder = record
        running = true
        record.startRecording()
        val readSize = maxOf(minBuffer, 3_200)
        val maxBytes = sampleRate * maxDurationS * 2
        worker = Thread {
            val buffer = ByteArray(readSize)
            var total = 0
            try {
                while (running && total < maxBytes) {
                    val read = record.read(buffer, 0, buffer.size)
                    if (read > 0) {
                        synchronized(pcm) { pcm.write(buffer, 0, read) }
                        total += read
                    } else if (read < 0) {
                        break
                    }
                }
            } catch (_: Exception) {
                // Stopping/releasing the recorder from another thread can interrupt read().
            } finally {
                running = false
            }
        }.apply {
            name = "supervision-wav-recorder"
            isDaemon = true
            start()
        }
    }

    /** Stop recording and return a complete WAV file, or null when nothing was captured. */
    fun stop(): ByteArray? {
        val record = recorder
        if (record == null) {
            running = false
            return null
        }
        running = false
        try {
            record.stop()
        } catch (_: Exception) {
            // Recorder may already be stopped by the system.
        }
        val thread = worker
        worker = null
        try {
            thread?.join(1_500)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        recorder = null
        try {
            record.release()
        } catch (_: Exception) {
            // Ignore release failures during teardown.
        }
        val raw = synchronized(pcm) { pcm.toByteArray() }
        return if (raw.isEmpty()) null else pcm16Wav(raw, sampleRate)
    }

    fun cancel() {
        stop()
        synchronized(pcm) { pcm.reset() }
    }
}
