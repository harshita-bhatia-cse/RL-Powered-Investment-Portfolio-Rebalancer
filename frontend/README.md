# React migration

The dashboard navigation is the first React component. Existing pages and API
handlers continue to run through the current dashboard while migration proceeds.

From this directory, run `npm.cmd ci` and `npm.cmd run build` on Windows. The build
creates `src/web/static/react/navigation.js`, served by the existing FastAPI app.
Restart the dashboard if necessary and refresh the browser after rebuilding.
