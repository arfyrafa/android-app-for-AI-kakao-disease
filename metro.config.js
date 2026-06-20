const { getDefaultConfig } = require('expo/metro-config');

const config = getDefaultConfig(__dirname);

// Tambahkan ekstensi .tflite ke resolver assetExts agar Metro mengenalnya sebagai static asset
config.resolver.assetExts.push('tflite');

module.exports = config;
