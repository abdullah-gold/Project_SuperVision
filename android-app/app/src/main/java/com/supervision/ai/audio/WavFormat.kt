package com.supervision.ai.audio

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Build a standard 44-byte PCM16 RIFF/WAVE header for mono audio. */
fun wavHeader(
    pcmBytes: Int,
    sampleRate: Int = 16_000,
    channels: Int = 1,
    bitsPerSample: Int = 16,
): ByteArray {
    val byteRate = sampleRate * channels * bitsPerSample / 8
    val blockAlign = channels * bitsPerSample / 8
    val buffer = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    buffer.put("RIFF".toByteArray(Charsets.US_ASCII))
    buffer.putInt(36 + pcmBytes)
    buffer.put("WAVE".toByteArray(Charsets.US_ASCII))
    buffer.put("fmt ".toByteArray(Charsets.US_ASCII))
    buffer.putInt(16)
    buffer.putShort(1)
    buffer.putShort(channels.toShort())
    buffer.putInt(sampleRate)
    buffer.putInt(byteRate)
    buffer.putShort(blockAlign.toShort())
    buffer.putShort(bitsPerSample.toShort())
    buffer.put("data".toByteArray(Charsets.US_ASCII))
    buffer.putInt(pcmBytes)
    return buffer.array()
}

/** Wrap little-endian PCM16 bytes in a complete WAV file. */
fun pcm16Wav(pcm: ByteArray, sampleRate: Int = 16_000): ByteArray {
    val out = ByteArrayOutputStream(pcm.size + 44)
    out.write(wavHeader(pcm.size, sampleRate))
    out.write(pcm)
    return out.toByteArray()
}
