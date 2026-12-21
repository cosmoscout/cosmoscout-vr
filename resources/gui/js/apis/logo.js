////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-FileCopyrightText: University of Bremen
// SPDX-License-Identifier: MIT

/**
 * The logo
 */
class LogoApi extends IApi {
  /**
   * @inheritDoc
   */
  name = 'logo';

  /**
   * @type {HTMLElement}
   */
  _logoRoot;

  /**
   * @type {HTMLElement}
   */
  _logoImage;

  /**
   * @type {HTMLElement}
   */
  _logoText;

  /**
   * @inheritDoc
   */
  init() {
    this._logoRoot = document.getElementById('logo');
    this._logoImage = document.getElementById('logo-image');
    this._logoText = document.getElementById('logo-text');
  }

  setLogo(path) {
    this._logoImage.src = path;
  }

  setHeight(height) {
    this._logoRoot.style.height = height;
  }
}
