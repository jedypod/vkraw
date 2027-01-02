// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Match the standalone diagrams in both light and dark book themes.
if (document.querySelector('.mermaid')) {
    mermaid.initialize({
        startOnLoad: true,
        theme: 'base',
        themeVariables: {
            darkMode: true,
            background: '#1c1c1c',
            primaryColor: '#333333',
            primaryTextColor: '#eeeeee',
            primaryBorderColor: '#929292',
            secondaryColor: '#383838',
            tertiaryColor: '#242424',
            lineColor: '#bcbcbc',
            textColor: '#eeeeee',
            clusterBkg: '#242424',
            clusterBorder: '#626262',
            edgeLabelBackground: '#1c1c1c',
            actorBkg: '#333333',
            actorBorder: '#929292',
            actorTextColor: '#eeeeee',
            signalColor: '#cccccc',
            signalTextColor: '#eeeeee',
            noteBkgColor: '#353535',
            noteBorderColor: '#999999',
            noteTextColor: '#eeeeee',
        },
    });
}
