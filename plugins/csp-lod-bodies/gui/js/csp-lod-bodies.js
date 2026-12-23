////////////////////////////////////////////////////////////////////////////////////////////////////
//                               This file is part of CosmoScout VR                               //
////////////////////////////////////////////////////////////////////////////////////////////////////

// SPDX-FileCopyrightText: German Aerospace Center (DLR) <cosmoscout@dlr.de>
// SPDX-License-Identifier: MIT

(() => {
  /**
   * LOD Bodies Api
   */
  class LODBodiesApi extends IApi {
    /**
     * @inheritDoc
     */
    name = 'lodBodies';

    /**
     * @inheritDoc
     */
    init() {
      CosmoScout.gui.initSlider('lodBodies.setHeightRange', -12.0, 21.0, 0.1, [-8, 12]);
      CosmoScout.gui.initSlider('lodBodies.setSlopeRange', 0.0, 90.0, 1.0, [0, 45]);
      CosmoScout.gui.initSlider('lodBodies.setTerrainLod', 1.0, 75.0, 0.1, [15]);
      CosmoScout.gui.initSlider('lodBodies.setAutoLoDRange', 1.0, 75.0, 0.1, [10, 40]);
      CosmoScout.gui.initSlider('lodBodies.setTextureGamma', 0.1, 3.0, 0.01, [1.0]);
    }

    /**
     * Updates the catalog for one channel's active map server.
     *
     * @param isElevation {bool}
     * @param sourceName {string}
     * @param layersJSON {string}
     * @param combinationName {string}
     * @param selectedLayersJSON {string}
     */
    setAvailableLayers(isElevation, sourceName, layersJSON, combinationName, selectedLayersJSON) {
      const channel = isElevation ? 'dem' : 'img';
      const channelLabel = isElevation ? 'elevation' : 'image';
      const container = document.getElementById(`lodbodies-${channel}-available-layers`);
      const applyButton = document.getElementById(`lodbodies-${channel}-combine-layers`);
      const nameInput = document.getElementById(`lodbodies-${channel}-layer-name`);
      if (container === null || applyButton === null || nameInput === null) {
        return;
      }

      this._layerEditors = this._layerEditors || {};
      const editor = this._layerEditors[channel] || {};
      if (editor.sourceName !== sourceName || editor.combinationName !== combinationName) {
        nameInput.value = combinationName;
      }
      editor.sourceName = sourceName;
      editor.combinationName = combinationName;
      this._layerEditors[channel] = editor;

      CosmoScout.gui.clearHtml(container);
      let layers = [];
      let selectedLayers = [];
      try {
        const parsedLayers = JSON.parse(layersJSON);
        layers = Array.isArray(parsedLayers) ? parsedLayers : [];
      } catch (error) {
        this.setDiscoveryStatus(error.message);
      }
      try {
        const parsedSelected = JSON.parse(selectedLayersJSON);
        selectedLayers = Array.isArray(parsedSelected) ? parsedSelected : [];
      } catch (error) {
        this.setDiscoveryStatus(error.message);
      }

      if (sourceName === '' || layers.length === 0) {
        const message = document.createElement('small');
        message.textContent = sourceName === '' ?
            `Select an ${channelLabel} dataset to choose layers.` :
            'No discovered layers are available yet.';
        container.appendChild(message);
      } else {
        layers.forEach((layer) => {
          const row = document.createElement('div');
          row.className = 'd-flex align-items-center mb-1';

          const label = document.createElement('label');
          label.className = 'checklabel flex-grow-1 mb-0';

          const checkbox = document.createElement('input');
          checkbox.type = 'checkbox';
          checkbox.className = 'lodbodies-layer-checkbox';
          checkbox.value = layer.name;
          checkbox.checked = selectedLayers.includes(layer.name);
          checkbox.addEventListener('change', () => { this._updateCombineButton(isElevation); });

          const checkIcon = document.createElement('i');
          checkIcon.className = 'material-icons';

          const text = document.createElement('span');
          text.textContent = `${layer.title} (${layer.name})`;

          label.append(checkbox, checkIcon, text);
          row.appendChild(label);

          ['up', 'down'].forEach((direction) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'btn btn-link btn-sm';
            button.textContent = direction === 'up' ? '↑' : '↓';
            button.setAttribute('aria-label', `Move ${layer.name} ${direction}`);
            button.addEventListener('click', () => {
              CosmoScout.gui.moveElement(row, direction);
              this._updateCombineButton(isElevation);
            });
            row.appendChild(button);
          });

          container.appendChild(row);
        });
      }

      const refreshButton = document.getElementById('lodbodies-refresh-maps');
      if (refreshButton !== null) {
        refreshButton.onclick = () => {
          this.setDiscoveryStatus('Checking configured image and elevation map servers...');
          CosmoScout.callNative('lodBodies.refreshMaps').catch((error) => {
            this.setDiscoveryStatus(error.message);
          });
        };
      }

      nameInput.oninput = () => { this._updateCombineButton(isElevation); };
      applyButton.onclick = () => {
        const selected = [...container.querySelectorAll('.lodbodies-layer-checkbox:checked')]
            .map((checkbox) => checkbox.value);
        if (selected.length === 0 || editor.sourceName === '') {
          return;
        }

        this.setDiscoveryStatus(`Saving ${channelLabel} layer set...`);
        CosmoScout.callNative('lodBodies.combineLayers', Boolean(isElevation), editor.sourceName,
            nameInput.value, JSON.stringify(selected))
            .catch((error) => { this.setDiscoveryStatus(error.message); });
      };

      this._updateCombineButton(isElevation);
    }

    /**
     * Sets the map discovery status message.
     *
     * @param status {string}
     */
    setDiscoveryStatus(status) {
      const element = document.getElementById('lodbodies-map-discovery-status');
      if (element !== null) {
        element.textContent = status;
      }
    }

    /**
     * Enables the combine button only when at least one layer is selected.
     */
    _updateCombineButton(isElevation) {
      const channel = isElevation ? 'dem' : 'img';
      const editor = this._layerEditors === undefined ? undefined : this._layerEditors[channel];
      const container = document.getElementById(`lodbodies-${channel}-available-layers`);
      const button = document.getElementById(`lodbodies-${channel}-combine-layers`);
      const nameInput = document.getElementById(`lodbodies-${channel}-layer-name`);
      if (container !== null && button !== null && nameInput !== null) {
        button.disabled = editor === undefined || editor.sourceName === '' ||
            nameInput.value.trim() === '' ||
            container.querySelectorAll('.lodbodies-layer-checkbox:checked').length === 0;
      }
    }

    /**
     * This is called from the plugin whenever the auto-lod feature is enabled or disabled.
     *
     * @param enable {bool}
     */
    enableTerrainLodSlider(enable) {
      const terrainLod = document.querySelector('[data-callback="lodBodies.setTerrainLod"]');

      if (enable) {
        terrainLod.classList.remove('unresponsive');
      } else {
        terrainLod.classList.add('unresponsive');
      }
    }

    /**
     * Sets an elevation data copyright tooltip
     * TODO Remove jQuery
     *
     * @param copyright {string}
     */
    // eslint-disable-next-line class-methods-use-this
    setElevationDataCopyright(copyright) {
      $('#lodbodies-dem-data-copyright')
          .tooltip({placement: 'top'})
          .attr('data-original-title', `© ${copyright}`);
    }

    /**
     * Sets a map data copyright tooltip
     * TODO Remove jQuery
     *
     * @param copyright {string}
     */
    // eslint-disable-next-line class-methods-use-this
    setMapDataCopyright(copyright) {
      $('#lodbodies-img-data-copyright')
          .tooltip({placement: 'bottom'})
          .attr('data-original-title', `© ${copyright}`);
    }
  }

  CosmoScout.init(LODBodiesApi);
})();
